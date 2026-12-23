//! NemoChonk decode with the residual streams on the GPU: one token at a time, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it.
//! Above top_k, sparse selection uses the same packed keys as prompt processing.
use crate::backend::Buf;
use crate::deepseek::mat::{Mat, dev::{Dev, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf, pub qnw: Buf, pub qnb: Buf }

pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

pub(super) struct RouteBuffer {
    buf: Buf,
    ptr: usize,
    wait: crate::backend::SignalWaiter,
}

impl RouteBuffer {
    pub(super) fn new(d: &Dev, n: usize) -> Option<Self> {
        if std::env::var_os("STRATA_NEMO_ASYNC_ROUTE").is_none() || be(d).name() != "vulkan" { return None; }
        let wait = be(d).signal_waiter()?;
        let (buf, ptr) = be(d).read_mailbox(n).ok()?;
        Some(Self { buf, ptr: ptr as usize, wait })
    }
}

pub(super) enum Route {
    Ready(Vec<f32>, Vec<f32>),
    Pending(crate::backend::HostSignal, usize, usize),
}

pub(super) struct NemoDev {
    /// HIP runs dense attention on device and uses host selection past top_k.
    pub cache_rows: usize,
    pub route_buf: Option<RouteBuffer>,
    pub n: usize,
    pub xs: Buf,
    pub cur: Buf,
    /// Block input of the FFN (floats 0..n) and router input (n..2n), read back together.
    pub fin: Buf,
    pub upd: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub ik: Buf,
    pub att: Buf,
    pub logits: Buf,
    pub head_read: Buf,
    pub out_norm: Buf,
    /// Rows of the on-device K/V caches (the model's context).
    pub ctx: usize,
    /// Indexer scratch past `top_k` keys: the normed query, its two projections, the scores and the selected ids.
    pub idx_norm: Buf,
    pub idx_q_out: Buf,
    pub idx_w_out: Buf,
    pub sel_scores: Buf,
    pub sel_ids: Buf,
    pub layers: Vec<DevLayer>,
}

/// Dimensions the attention ops need.
#[derive(Clone, Copy)]
pub(super) struct AttnDims { pub nh: usize, pub hd: usize, pub id: usize, pub ih: usize, pub top_k: usize }

fn be(d: &Dev) -> &dyn crate::backend::Backend { &*d.parts[0].be }

pub(super) fn upload(d: &Dev, v: &[f32]) -> Option<Buf> {
    let b = be(d).alloc(4 * v.len().max(1)).ok()?;
    be(d).put(v, &b, 0).ok()?;
    Some(b)
}

pub(super) fn zeros(d: &Dev, n: usize) -> Option<Buf> { be(d).zeros::<f32>(n).ok() }

pub(super) fn hc_buf(d: &Dev, read: &[f32], write: &[f32], mix: &[f32]) -> Option<DevHc> {
    let all: Vec<f32> = read.iter().chain(write).chain(mix).copied().collect();
    upload(d, &all).map(DevHc)
}

impl DevHc {
    fn read(&self) -> u64 { self.0.addr() }
    fn write(&self) -> u64 { self.0.addr() + 12 }
    fn mix(&self) -> u64 { self.0.addr() + 24 }
}

/// Matrices of one op, all in VRAM on the first GPU.
fn resident(d: &Dev, ms: &[&Mat]) -> bool { ms.iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED)) }

impl NemoDev {
    fn a(b: &Buf) -> u64 { b.addr() }

    /// The embedding into all three streams.
    pub fn embed(&self, d: &Dev, emb: &[f32]) -> Option<()> {
        for s in 0..3 { be(d).put(emb, &self.xs, s * self.n).ok()?; }
        Some(())
    }

    /// The router input of layer `il` (the streams before its mixer) into `fin[n..]`.
    pub fn route_read(&self, d: &Dev, il: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read(Self::a(&self.xs), Self::a(w), Self::a(norm), Self::a(&self.fin) + 4 * self.n as u64, self.n, eps).ok()
    }

    /// The mixer's block input, then the mixer into `upd`, then the stream write.
    fn mixer_io(&self, d: &Dev, il: usize, eps: f32, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_read(Self::a(&self.xs), l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), self.n, eps).ok()?;
        run()?;
        be(d).nemo_write(Self::a(&self.xs), l.attn_hc.mix(), l.attn_hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// Recurrent layer `il`, queued.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, eps, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, h, dk, dv, r, eps, 1e-6, dmin))
    }

    /// Attention layer `il` at position `pos`, queued: q, k, v and the indexer key from the block input, the cache row, the
    /// attention over the `pos + 1` keys, the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn(&self, d: &Dev, il: usize, ms: [&Mat; 7], norm_eps: f32, dims: AttnDims, pos: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k, idx_q, idx_w] = ms;
        if !resident(d, &ms) || pos >= self.ctx { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *o, *idx_q, *idx_w];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, ih, top_k } = dims;
        self.mixer_io(d, il, eps, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            if b.name() == "vulkan" && super::forward::fast()
                && std::env::var_os("STRATA_NEMO_LEGACY_IO").is_none()
                && self.n % 256 == 0 && ts[..4].iter().all(|t| t.cols == self.n) {
                // upd is overwritten by the output projection after the four reads.
                let xq = self.upd.addr();
                b.quant_xq(cur, self.n, self.n, 1, xq).ok()?;
                b.batch(&mut || {
                    b.gemvq2(&ts[0], &ts[3], cur, self.n, xq, self.q.addr(), self.ik.addr(), 1)?;
                    b.gemvq2(&ts[1], &ts[2], cur, self.n, xq, self.k.addr(), self.v.addr(), 1)
                }).ok()?;
            } else {
                b.gemv(&ts[0], cur, Self::a(&self.q)).ok()?;
                b.gemv(&ts[1], cur, Self::a(&self.k)).ok()?;
                b.gemv(&ts[2], cur, Self::a(&self.v)).ok()?;
                b.gemv(&ts[3], cur, Self::a(&self.ik)).ok()?;
            }
            b.nemo_kv_half(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos, hd, id, norm_eps).ok()?;
            let sparse = pos + 1 > top_k;
            if sparse {
                // Past top_k keys the indexer picks which ones a query sees: the same selection the host path makes
                // (`attention`), run on the device so the whole token stays on the GPU path.
                b.nemo_ln(cur, Self::a(&kv.qnw), Self::a(&kv.qnb), Self::a(&self.idx_norm), self.n, norm_eps).ok()?;
                b.gemv(&ts[5], Self::a(&self.idx_norm), Self::a(&self.idx_q_out)).ok()?;
                b.gemv(&ts[6], cur, Self::a(&self.idx_w_out)).ok()?;
                b.nemo_select_half(Self::a(&self.idx_q_out), Self::a(&self.idx_w_out), Self::a(&kv.ic), Self::a(&self.sel_scores), Self::a(&self.sel_ids),
                    1, pos + 1, 1.0 / ((id * ih) as f32).sqrt()).ok()?;
            }
            // Selection is finished; reuse its scratch for partial softmaxes.
            let n = (pos + 1).min(top_k);
            if hd == 256 && (256..=2048).contains(&n) && b.name() == "vulkan"
                && super::forward::fast() && std::env::var_os("STRATA_NEMO_NOSPLIT").is_none() {
                let ids = if sparse { self.sel_ids.addr() } else { 0 };
                b.nemo_split(self.q.addr(), kv.kc.addr(), kv.vc.addr(), ids, self.att.addr(), self.sel_scores.addr(), n, nh).ok()?;
            } else if !sparse {
                b.nemo_attn_half(self.q.addr(), kv.kc.addr(), kv.vc.addr(), self.att.addr(), n, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            } else {
                b.nemo_attend_half(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&self.sel_ids), Self::a(&self.att), pos, 1, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            }
            b.gemv(&ts[4], Self::a(&self.att), Self::a(&self.upd)).ok()
        })?;
        drop(owned);
        Some(())
    }

    /// Keep both projections on device, retaining the original CPU activation for parity.
    pub fn dense(&self, d: &Dev, il: usize, eps: f32, up: &Mat, down: &Mat, activation: fn(f32) -> f32) -> Option<()> {
        if !resident(d, &[up, down]) || up.rows * 4 > self.logits.len() { return None; }
        let p = &d.parts[0];
        let f = self.layers[il].ffn.as_ref()?;
        let (_owned, ts) = d.tensors(p, &[&[*up, *down]])?;
        p.be.nemo_read(self.xs.addr(), f.hc.read(), f.norm.addr(), self.fin.addr(), self.n, eps).ok()?;
        p.be.gemv(&ts[0], self.fin.addr(), self.logits.addr()).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let mut values = p.be.get::<f32>(&self.logits, 0, up.rows).ok()?;
        for v in &mut values { *v = activation(*v); }
        p.be.put(&values, &self.logits, 0).ok()?;
        p.be.gemv(&ts[1], self.logits.addr(), self.upd.addr()).ok()?;
        p.be.nemo_write(self.xs.addr(), f.hc.mix(), f.hc.write(), self.upd.addr(), self.n).ok()
    }

    /// Both projections use the pre-mixer streams. Read them early so host
    /// routing and CPU experts can run while the GPU computes the mixer.
    pub fn early_route(&self, d: &Dev, ms: [&Mat; 5]) -> Option<Route> {
        let [gate, lat, up, down, out] = ms;
        let p = &d.parts[0];
        let n = gate.rows + lat.rows;
        if !resident(d, &ms) || p.be.name() != "vulkan" || self.n % 256 != 0
            || [gate, lat, up].iter().any(|m| m.cols != self.n)
            || n.max(up.rows) * 4 > self.logits.len() || lat.rows > self.n
            || down.rows != self.n || out.rows != self.n || out.cols != lat.rows { return None; }
        let (_owned, ts) = d.tensors(p, &[&[*gate, *lat]])?;
        let route = self.fin.addr() + 4 * self.n as u64;
        let qr = self.upd.addr();
        p.be.quant_xq(route, self.n, self.n, 1, qr).ok()?;
        let mailbox = self.route_buf.as_ref().filter(|m| m.buf.len() >= 4*n);
        let dst = mailbox.map_or(self.logits.addr(), |m| m.buf.addr());
        p.be.gemvq2(&ts[0], &ts[1], route, self.n, qr, dst,
            dst + 4 * gate.rows as u64, 1).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        if mailbox.is_some() {
            let signal = p.be.kick_signal().expect("route submission").expect("Vulkan timeline");
            return Some(Route::Pending(signal, gate.rows, n));
        }
        let mut logits = p.be.get(&self.logits, 0, n).ok()?;
        let latent = logits.split_off(gate.rows);
        Some(Route::Ready(logits, latent))
    }

    pub fn finish_route(&self, route: Route) -> (Vec<f32>, Vec<f32>) {
        match route {
            Route::Ready(g, l) => (g, l),
            Route::Pending(signal, split, n) => {
                let m = self.route_buf.as_ref().unwrap();
                (m.wait)(signal).expect("router readback");
                // The device lock serializes layers. The coherent mapping lives
                // with buf and only the completed router dispatch writes it.
                assert!(4*n <= m.buf.len());
                let mut g = unsafe { std::slice::from_raw_parts(m.ptr as *const f32, n) }.to_vec();
                let l = g.split_off(split);
                (g, l)
            }
        }
    }

    pub fn shared_async(&self, d: &Dev, il: usize, eps: f32, up: &Mat, down: &Mat, lim: f32) -> Option<()> {
        let p = &d.parts[0];
        let f = self.layers[il].ffn.as_ref()?;
        let (_owned, ts) = d.tensors(p, &[&[*up, *down]])?;
        p.be.nemo_read(self.xs.addr(), f.hc.read(), f.norm.addr(), self.fin.addr(), self.n, eps).ok()?;
        p.be.quant_xq(self.fin.addr(), self.n, self.n, 1, self.cur.addr()).ok()?;
        p.be.gemvq(&ts[0], self.fin.addr(), self.n, self.cur.addr(), self.logits.addr(), up.rows, 1).ok()?;
        p.be.relu_sqr(self.logits.addr(), up.rows, lim).ok()?;
        p.be.gemv(&ts[1], self.logits.addr(), self.cur.addr()).ok()?;
        p.be.kick().ok()
    }

    /// Keep the shared output in cur until moe_write. Only routing and latent
    /// activations cross to the host for the mixed CPU/GPU expert pass.
    pub fn moe_read(&self, d: &Dev, il: usize, eps: f32, ms: [&Mat; 5], lim: f32) -> Option<(Vec<f32>, Vec<f32>)> {
        if !resident(d, &ms) { return None; }
        let [gate, lat, up, down, out] = ms;
        let p = &d.parts[0];
        let f = self.layers[il].ffn.as_ref()?;
        let n = gate.rows + lat.rows;
        if (n + up.rows) * 4 > self.logits.len() || lat.rows * 4 > self.fin.len()
            || down.rows != self.n || out.rows != self.n || out.cols != lat.rows { return None; }
        let (_owned, ts) = d.tensors(p, &[&[*gate, *lat, *up, *down]])?;
        let y = |i: usize| self.logits.addr() + 4 * i as u64;
        let route = self.fin.addr() + 4 * self.n as u64;
        p.be.nemo_read(self.xs.addr(), f.hc.read(), f.norm.addr(), self.fin.addr(), self.n, eps).ok()?;
        if p.be.name() == "vulkan" && self.n % 256 == 0 && ts[..3].iter().all(|t| t.cols == self.n) {
            // Distinct scratch for the two inputs. The shared output reuses cur after the batch.
            let (qr, qc) = (self.upd.addr(), self.cur.addr());
            p.be.quant_xq(route, self.n, self.n, 1, qr).ok()?;
            p.be.quant_xq(self.fin.addr(), self.n, self.n, 1, qc).ok()?;
            p.be.batch(&mut || {
                p.be.gemvq2(&ts[0], &ts[1], route, self.n, qr, y(0), y(gate.rows), 1)?;
                p.be.gemvq(&ts[2], self.fin.addr(), self.n, qc, y(n), up.rows, 1)
            }).ok()?;
        } else {
            p.be.gemv(&ts[0], route, y(0)).ok()?;
            p.be.gemv(&ts[1], route, y(gate.rows)).ok()?;
            p.be.gemv(&ts[2], self.fin.addr(), y(n)).ok()?;
        }
        p.be.relu_sqr(y(n), up.rows, lim).ok()?;
        p.be.gemv(&ts[3], y(n), self.cur.addr()).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let mut logits = p.be.get(&self.logits, 0, n).ok()?;
        let latent = logits.split_off(gate.rows);
        Some((logits, latent))
    }

    /// Single-token Gyro experts. Reuse logits after the shared expert, keep
    /// resident rows on the device and append only the CPU-computed rows.
    #[allow(clippy::too_many_arguments)]
    pub fn experts(&self, d: &Dev, il: usize, up: &[Mat], down: &[Mat], lat: &[f32],
                   slots: &[usize], weights: &[(usize, f32)], norm: &[f32], out: &Mat,
                   signs: &[f32], block: usize, limit: f32, eps: f32,
                   cpu: impl FnOnce() -> Vec<Vec<f32>>) -> Option<()> {
        use crate::deepseek::mat::dev::expert_offsets;
        use crate::quant::GgmlType::TQ2T;
        const N: usize = 768;
        const F: usize = 4096;
        const K: usize = 10;
        let g = up.len();
        let b = be(d);
        if g == 0 || g > K || down.len() != g || lat.len() != N || norm.len() != N
            || weights.len() != K || slots.len() != K || signs.len() != F || b.name() != "vulkan"
            || self.logits.len() < 4 * (K*(F+N) + 2*N + F + 4*K)
            || out.cols != N || out.rows != self.n || !resident(d, &[out]) { return None; }
        let offsets = |ms: &[Mat], rows, cols| {
            let ptrs = ms.iter().map(|m| {
                if (m.rows, m.cols, m.ty) != (rows, cols, TQ2T) || m.scale != 1. || !resident(d, &[m]) { return None; }
                Some(d.tensor(m.gpu?).ptr)
            }).collect::<Option<Vec<_>>>()?;
            expert_offsets(&ptrs)
        };
        let (ua, us, ui) = offsets(up, F, N)?;
        let (da, ds, di) = offsets(down, N, F)?;
        // GPU and CPU contributions are each accumulated in router order.
        let mut order = std::array::from_fn::<_, K, _>(|j| j);
        order.sort_unstable_by_key(|&j| (j >= g, slots[j]));
        let mut data = Vec::with_capacity(2*N + F + 4*K);
        data.extend_from_slice(lat);
        data.extend_from_slice(signs);
        data.extend_from_slice(norm);
        let ids = data.len();
        data.extend(ui.iter().chain(&di).map(|&i| f32::from_bits(i as u32)));
        let indices = data.len();
        data.extend(order.map(|i| f32::from_bits(i as u32)));
        data.extend(order.map(|i| weights[slots[i]].1));
        let at = |i: usize| self.logits.addr() + 4 * i as u64;
        let act = data.len();
        let rows = act + g * F;
        b.put(&data, &self.logits, 0).ok()?;
        b.moe_gemv(TQ2T, F, N, ua, us, at(ids), g, at(0), N, g, at(act), None, 0).ok()?;
        b.relu_hadamard(at(act), at(N), F, block, g, limit).ok()?;
        b.moe_gemv(TQ2T, N, F, da, ds, at(ids+g), g, at(act), F, 1, at(rows), None, 0).ok()?;
        if g < K {
            b.kick().ok()?;
            let rest = cpu();
            assert!(rest.len() == K-g && rest.iter().all(|row| row.len() == N));
            b.put(&rest.concat(), &self.logits, rows + g*N).ok()?;
        }
        b.nemo_finish(at(rows), at(indices), at(indices+K), at(N+F), self.fin.addr(), g, eps).ok()?;
        self.project_sum(d, il, out)
    }

    pub fn moe_write(&self, d: &Dev, il: usize, out: &Mat, latent: &[f32]) -> Option<()> {
        be(d).put(latent, &self.fin, 0).ok()?;
        self.project_sum(d, il, out)
    }

    fn project_sum(&self, d: &Dev, il: usize, out: &Mat) -> Option<()> {
        let p = &d.parts[0];
        let f = self.layers[il].ffn.as_ref()?;
        let (_owned, ts) = d.tensors(p, &[&[*out]])?;
        p.be.gemv(&ts[0], self.fin.addr(), self.upd.addr()).ok()?;
        p.be.add(self.upd.addr(), self.cur.addr(), self.n).ok()?;
        p.be.nemo_write(self.xs.addr(), f.hc.mix(), f.hc.write(), self.upd.addr(), self.n).ok()
    }

    /// The FFN's block input and router input of layer `il`, read back in one trip.
    pub fn ffn_in(&self, d: &Dev, il: usize, eps: f32) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let n = self.n;
        let mut v = be(d).get::<f32>(&self.fin, 0, if f.route.is_some() { 2 * n } else { n }).ok()?;
        let routed = f.route.is_some().then(|| v.split_off(n));
        Some((v, routed))
    }

    /// The FFN's output of layer `il` goes up and into the streams (queued).
    pub fn ffn_out(&self, d: &Dev, il: usize, upd: &[f32]) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).put(upd, &self.upd, 0).ok()?;
        be(d).nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// The three streams (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The head: the streams weighted and normed, then the output projection; the logits come back.
    pub fn head(&self, d: &Dev, out_w: &Mat, eps: f32) -> Option<Vec<f32>> {
        if !resident(d, &[out_w]) { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        p.be.nemo_read(Self::a(&self.xs), Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps).ok()?;
        p.be.gemv(&ts[0], Self::a(&self.cur), Self::a(&self.logits)).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = p.be.get::<f32>(&self.logits, 0, out_w.rows).ok()?;
        drop(owned);
        Some(y)
    }

    /// Rows `0..rows` of layer `il`'s caches: K, V, indexer keys.
    pub fn kv_down(&self, d: &Dev, il: usize, rows: usize, dims: AttnDims) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let kv = self.layers[il].kv.as_ref()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let b = be(d);
        let read = |buf: &Buf, len| -> Option<Vec<f32>> {
            Some(b.get::<u16>(buf, 0, len).ok()?.into_iter().map(|x| half::f16::from_bits(x).to_f32()).collect())
        };
        Some((read(&kv.kc, rows * dims.hd)?, read(&kv.vc, rows * dims.hd)?, read(&kv.ic, rows * dims.id)?))
    }

    pub fn kv_up_half(&self, d: &Dev, il: usize, k: &[u16], v: &[u16], idx: &[u16], start: usize, dims: AttnDims) -> Option<()> {
        self.append_half(d, il, &k[start*dims.hd..], &v[start*dims.hd..], &idx[start*dims.id..], start, dims)
    }

    pub fn append_half(&self, d: &Dev, il: usize, k: &[u16], v: &[u16], idx: &[u16], start: usize, dims: AttnDims) -> Option<()> {
        let kv = self.layers[il].kv.as_ref()?;
        for (src, dst, width) in [(k, &kv.kc, dims.hd), (v, &kv.vc, dims.hd), (idx, &kv.ic, dims.id)] {
            for (i, chunk) in src.chunks(1 << 20).enumerate() {
                be(d).put(chunk, dst, start*width + (i << 20)).ok()?;
            }
        }
        Some(())
    }

    pub fn packed_prefix(&self, d: &Dev, il: usize, rows: usize, dims: AttnDims) -> Option<[Vec<u16>; 3]> {
        let kv = self.layers[il].kv.as_ref()?;
        Some([be(d).get(&kv.kc, 0, rows*dims.hd).ok()?, be(d).get(&kv.vc, 0, rows*dims.hd).ok()?,
              be(d).get(&kv.ic, 0, rows*dims.id).ok()?])
    }

    pub fn kv_up(&self, d: &Dev, il: usize, k: &[f32], v: &[f32], idx: &[f32], start: usize, dims: AttnDims) -> Option<()> {
        let kv = self.layers[il].kv.as_ref()?;
        for (src, dst, width) in [(k, &kv.kc, dims.hd), (v, &kv.vc, dims.hd), (idx, &kv.ic, dims.id)] {
            let at = start * width;
            for (i, chunk) in src[at..].chunks(1 << 20).enumerate() {
                let packed: Vec<u16> = chunk.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
                be(d).put(&packed, dst, at + (i << 20)).ok()?;
            }
        }
        Some(())
    }
}

/// Three persistent residual rows, mixer input, router input, update and
/// shared output per token. None of these alias the expert staging area.
pub(super) struct Prompt {
    b: Buf,
    n: usize,
    pub nt: usize,
    attention: Option<Buf>,
}

// A 96-query tile keeps more radix selection waves busy near 256k.
// Cap the extra score storage at 32 MiB over the usual 64 MiB budget.
// Align long-context tiles to the score kernel's 16-query workgroups.
fn prompt_tile(nt: usize, keys: usize) -> usize {
    let rows = 16 * 1024 * 1024 / keys;
    let rows = if (65536..=262144).contains(&keys) {
        (rows / 16 * 16).max(96)
    } else { rows };
    nt.min(rows)
}

impl Prompt {
    pub fn new(d: &Dev, n: usize, xs: &[Vec<f32>]) -> Option<Self> {
        if be(d).name() != "vulkan" || n != 3072 || xs.iter().any(|x| x.len() != 3*n) { return None; }
        let b = be(d).alloc(7*4*n*xs.len()).ok()?;
        be(d).put(&xs.concat(), &b, 0).ok()?;
        Some(Self { b, n, nt: xs.len(), attention: None })
    }

    fn at(&self, slot: usize) -> u64 { self.b.addr() + (4*slot*self.n*self.nt) as u64 }

    pub fn inputs(&self, d: &Dev, nd: &NemoDev, il: usize, eps: f32) -> Option<()> {
        let l = &nd.layers[il];
        if let Some((w, norm)) = l.ffn.as_ref().and_then(|f| f.route.as_ref()) {
            be(d).nemo_prompt_read(self.at(0), w.addr(), norm.addr(), self.at(4), self.n, eps, self.nt).ok()?;
        }
        be(d).nemo_prompt_read(self.at(0), l.attn_hc.read(), l.attn_norm.addr(), self.at(3), self.n, eps, self.nt).ok()
    }

    pub fn mixer_io(&self) -> (u64, u64) { (self.at(3), self.at(5)) }

    // Q occupies the first 4096 columns of slots 5 and 6. The smaller
    // projections are read back together to maintain the host KV mirror.
    pub fn attention_project(&mut self, d: &Dev, ms: [&Mat; 5], o: &Mat, n_kv: usize) -> Option<Vec<f32>> {
        let nt = self.nt;
        if ms.iter().zip([4096, 256, 256, 128, 4]).any(|(m, rows)| m.rows != rows || m.cols != self.n)
            || o.cols != 4096 || o.rows != self.n
            || ms.iter().copied().chain([o]).any(|m| !d.on_first(m) || m.gpu == Some(STAGED)) { return None; }
        let tile = prompt_tile(nt, n_kv);
        let work = if n_kv > 2048 { tile*(n_kv+2048) + 65538 } else { n_kv*512 };
        let bytes = 4*(nt*4096 + work);
        if self.attention.as_ref().is_none_or(|b| b.len() < bytes) {
            self.attention = Some(be(d).alloc(bytes).ok()?);
        }
        let mut y = self.at(5);
        for (i, m) in ms.into_iter().enumerate() {
            if i == 4 && n_kv <= 2048 { break; }
            let mode = if i == 0 { 0 } else { crate::backend::SAME_X };
            be(d).gemm_dense(d.tensor(m.gpu?), nt, self.at(3), self.n, y, m.rows, mode).ok()?;
            y += (4*nt*m.rows) as u64;
        }
        be(d).get(&self.b, nt*(5*self.n+4096), nt*640).ok()
    }

    pub fn index_input(&self, d: &Dev) -> Option<Vec<f32>> {
        be(d).get::<f32>(&self.b, 3*self.n*self.nt, self.n*self.nt).ok()
    }

    // All projections from slot 3 are complete. Replace it with the
    // normalized input and write IQ over the consumed K/V projection rows.
    // The following four index weights per token remain live.
    pub fn index_project(&self, d: &Dev, m: &Mat, normed: &[f32]) -> Option<()> {
        if self.nt <= 4 || m.cols != self.n || m.rows != 512 || normed.len() != self.nt*self.n
            || !d.on_first(m) || m.gpu == Some(STAGED) { return None; }
        let iq = self.at(5) + (4*self.nt*4096) as u64;
        be(d).put(normed, &self.b, 3*self.nt*self.n).ok()?;
        be(d).gemm_dense(d.tensor(m.gpu?), self.nt, self.at(3), self.n, iq, 512, 0).ok()
    }

    pub fn attention_finish(&self, d: &Dev, cache: &DevKv, o: &Mat, p0: usize, k: &[f32], v: &[f32], iq: Option<&[f32]>) -> Option<()> {
        let nt = self.nt;
        let n = p0+nt;
        let tmp = self.attention.as_ref()?;
        let work = tmp.addr() + (4*4096*nt) as u64;
        let q = self.at(5);
        if n <= 2048 {
            if k.len() != n*256 || v.len() != n*256 { return None; }
            be(d).put(k, tmp, 4096*nt).ok()?;
            be(d).put(v, tmp, 4096*nt + 256*n).ok()?;
            be(d).nemo_attn_chunk(q, work, work+(4*256*n) as u64, tmp.addr(), p0, nt, 16, 256, 1./16.).ok()?;
        } else {
            if let Some(iq) = iq {
                if iq.len() != nt*512 { return None; }
                be(d).put(iq, &self.b, nt*(5*self.n+4096)).ok()?;
            }
            let tile = prompt_tile(nt, n);
            let ids = work + (4*(tile*n+65538)) as u64;
            for first in (0..nt).step_by(tile) {
                let count = tile.min(nt-first);
                let keys = p0 + first + count;
                let query = q + (4*(nt*4096+first*512)) as u64;
                let weights = q + (4*(nt*4736+first*4)) as u64;
                be(d).nemo_select_half(query, weights, cache.ic.addr(), work, ids, count, keys, 1./512f32.sqrt()).ok()?;
                let off = (4*first*4096) as u64;
                be(d).nemo_attend_half(q+off, cache.kc.addr(), cache.vc.addr(), ids, tmp.addr()+off, p0+first, count, 16, 1./16.).ok()?;
            }
        }
        be(d).gemm_dense(d.tensor(o.gpu?), nt, tmp.addr(), 4096, self.at(5), self.n, 0).ok()
    }

    pub fn attention_input(&self, d: &Dev) -> Option<Vec<Vec<f32>>> {
        let x = self.index_input(d)?;
        Some(x.chunks_exact(self.n).map(|row| row.to_vec()).collect())
    }

    pub fn attention_output(&self, d: &Dev, y: &[Vec<f32>]) -> Option<()> {
        be(d).put(&y.concat(), &self.b, 5*self.n*self.nt).ok()
    }

    pub fn after_mixer(&self, d: &Dev, nd: &NemoDev, il: usize, eps: f32) -> Option<()> {
        let l = &nd.layers[il];
        let hc = &l.attn_hc;
        be(d).nemo_prompt_write(self.at(0), hc.mix(), hc.write(), self.at(5), 0, self.n, self.nt).ok()?;
        if let Some(f) = &l.ffn {
            be(d).nemo_prompt_read(self.at(0), f.hc.read(), f.norm.addr(), self.at(3), self.n, eps, self.nt).ok()?;
        }
        Some(())
    }

    pub fn project(&self, d: &Dev, ms: [&Mat; 4], lim: f32) -> Option<(Vec<f32>, Vec<f32>)> {
        let [gate, lat, up, down] = ms;
        let io = (self.at(4), self.at(3), self.at(6));
        let (lg, la, _) = d.nemo_moe_chunk_in(gate, lat, up, down, &[], &[], self.nt, lim, Some(io))?;
        Some((lg, la))
    }

    pub fn finish(&self, d: &Dev, nd: &NemoDev, il: usize, up: &Mat, lat: &[f32]) -> Option<()> {
        let hc = &nd.layers[il].ffn.as_ref()?.hc;
        let w = d.tensor(up.gpu?);
        debug_assert_eq!(lat.len(), self.nt * up.cols);
        be(d).put(lat, &self.b, 4*self.n*self.nt).ok()?;
        be(d).gemm_dense(w, self.nt, self.at(4), up.cols, self.at(5), self.n, 0).ok()?;
        be(d).nemo_prompt_write(self.at(0), hc.mix(), hc.write(), self.at(5), self.at(6), self.n, self.nt).ok()
    }

    pub fn download(&self, d: &Dev, xs: &mut [Vec<f32>], all: bool) -> Option<()> {
        let first = if all { 0 } else { self.nt-1 };
        let rows = be(d).get::<f32>(&self.b, first*3*self.n, (self.nt-first)*3*self.n).ok()?;
        for (x, row) in xs[first..].iter_mut().zip(rows.chunks_exact(3*self.n)) { x.copy_from_slice(row); }
        Some(())
    }
}
