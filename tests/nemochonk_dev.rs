//! The GPU kernels of NemoChonk: the all-device decode (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`) and the
//! prompt-chunk path (`nemo_attn_chunk`, `nemo_conv_chunk`, `nemo_gdp_scan`) against plain f32 host code that follows
//! `src/nemochonk/forward.rs`. Every backend that opens: Vulkan and HIP (CUDA does not implement these kernels yet).
mod common;
use half::f16;
use rusting_strata::backend::Backend;

fn rand(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale }).collect()
}
fn r16(x: f32) -> f32 { f16::from_f32(x).to_f32() }
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
    (n / d.max(1e-30)).sqrt()
}

#[test]
fn nemo_read_write_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (n, eps) = (3072usize, 1e-5f32);
    let mut s = 7;
    let x = rand(3 * n, &mut s, 2.0);
    let (w, norm, mix, wr, u) = (rand(3, &mut s, 1.0), rand(n, &mut s, 1.5), rand(9, &mut s, 1.0), rand(3, &mut s, 1.0), rand(n, &mut s, 1.0));
    let (xb, wb, nb, ob) = (common::up(g, &x), common::up(g, &w), common::up(g, &norm), g.zeros::<f32>(n).unwrap());
    g.nemo_read(xb.addr(), wb.addr(), nb.addr(), ob.addr(), n, eps).unwrap();
    let got: Vec<f32> = common::down(g, &ob);
    let sum: Vec<f32> = (0..n).map(|e| (0..3).map(|s| w[s] * x[s * n + e]).sum()).collect();
    let inv = 1.0 / (sum.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
    let want: Vec<f32> = sum.iter().zip(&norm).map(|(v, w)| v * inv * w).collect();
    assert!(rel(&got, &want) < 1e-5, "nemo_read rel err {:e}", rel(&got, &want));
    let (mb, wrb, ub) = (common::up(g, &mix), common::up(g, &wr), common::up(g, &u));
    g.nemo_write(xb.addr(), mb.addr(), wrb.addr(), ub.addr(), n).unwrap();
    let got: Vec<f32> = common::down(g, &xb);
    let mut want = vec![0f32; 3 * n];
    for o in 0..3 { for e in 0..n { want[o * n + e] = (0..3).map(|i| mix[o * 3 + i] * x[i * n + e]).sum::<f32>() + wr[o] * u[e]; } }
    assert!(rel(&got, &want) < 1e-6, "nemo_write rel err {:e}", rel(&got, &want));
    }
}

#[test]
fn nemo_kv_and_attention_match_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (nh, hd, id, steps, eps) = (16usize, 256usize, 128usize, 40usize, 1e-5f32);
    let mut s = 11;
    let (nw, nb) = (rand(id, &mut s, 1.0), rand(id, &mut s, 0.3));
    let (nwb, nbb) = (common::up(g, &nw), common::up(g, &nb));
    let (kc, vc, ic) = (g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * hd).unwrap(), g.zeros::<f32>(steps * id).unwrap());
    let (kh, vh, ih) = (g.zeros::<u16>(steps * hd).unwrap(), g.zeros::<u16>(steps * hd).unwrap(), g.zeros::<u16>(steps * id).unwrap());
    let (mut hk, mut hv, mut hi) = (vec![], vec![], vec![]);
    for pos in 0..steps {
        let (k, v, ik) = (rand(hd, &mut s, 3.0), rand(hd, &mut s, 3.0), rand(id, &mut s, 3.0));
        let (kb, vb, ib) = (common::up(g, &k), common::up(g, &v), common::up(g, &ik));
        g.nemo_kv(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), kc.addr(), vc.addr(), ic.addr(), pos, hd, id, eps).unwrap();
        g.nemo_kv_half(kb.addr(), vb.addr(), ib.addr(), nwb.addr(), nbb.addr(), kh.addr(), vh.addr(), ih.addr(), pos, hd, id, eps).unwrap();
        hk.extend(k.iter().map(|&x| r16(x)));
        hv.extend(v.iter().map(|&x| r16(x)));
        let mean = ik.iter().sum::<f32>() / id as f32;
        let var = ik.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / id as f32;
        let inv = 1.0 / (var + eps).sqrt();
        hi.extend(ik.iter().zip(&nw).zip(&nb).map(|((x, w), b)| r16((x - mean) * inv * w + b)));
    }
    let (gk, gv, gi): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &kc), common::down(g, &vc), common::down(g, &ic));
    for (buf, expected) in [(&kh, &gk), (&vh, &gv), (&ih, &gi)] {
        let bits: Vec<u16> = common::down(g, buf);
        assert!(bits.iter().zip(expected).all(|(&x, &y)| f16::from_bits(x).to_f32() == y));
    }
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    eprintln!("cache entries that differ from the host's f16 rounding: k {} of {}, v {} of {}, idx {} of {}", diff(&gk, &hk), hk.len(), diff(&gv, &hv), hv.len(), diff(&gi, &hi), hi.len());
    assert_eq!(diff(&gk, &hk), 0, "K rows are not the host's f16 values");
    assert_eq!(diff(&gv, &hv), 0, "V rows are not the host's f16 values");
    assert!(rel(&gi, &hi) < 1e-3, "indexer key rel err {:e}", rel(&gi, &hi));
    // Attention over the cache the host built.
    let q = rand(nh * hd, &mut s, 1.0);
    let (qb, ob) = (common::up(g, &q), g.zeros::<f32>(nh * hd).unwrap());
    let (hkb, hvb) = (common::up(g, &hk), common::up(g, &hv));
    g.nemo_attn(qb.addr(), hkb.addr(), hvb.addr(), ob.addr(), steps, hd, nh, 1.0 / (hd as f32).sqrt()).unwrap();
    let got: Vec<f32> = common::down(g, &ob);
    g.nemo_attn_half(qb.addr(), kh.addr(), vh.addr(), ob.addr(), steps, hd, nh, 1.0 / (hd as f32).sqrt()).unwrap();
    assert!(rel(&common::down::<f32>(g, &ob), &got) < 1e-5);
    let mut want = vec![0f32; nh * hd];
    for h in 0..nh {
        let mut p: Vec<f32> = (0..steps).map(|j| q[h * hd..(h + 1) * hd].iter().zip(&hk[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
        let mx = p.iter().cloned().fold(f32::MIN, f32::max);
        let mut z = 0f32;
        for x in p.iter_mut() { *x = (*x - mx).exp(); z += *x; }
        for (j, x) in p.iter().enumerate() { let w = x / z; for d in 0..hd { want[h * hd + d] += w * hv[j * hd + d]; } }
    }
    assert!(rel(&got, &want) < 1e-5, "nemo_attn rel err {:e}", rel(&got, &want));
    }
}

/// Attention of a chunk of queries (`nemo_attn_chunk`): plain causal attention over all preceding keys, f16-rounded K/V.
#[test]
fn nemo_attn_chunk_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (nh, hd) = (16usize, 256usize);
    let mut s = 31;
    for (p0, nt) in [(19usize, 37usize), (0, 5)] {
        let n = p0 + nt;
        let q = rand(nt * nh * hd, &mut s, 1.0);
        let kc: Vec<f32> = rand(n * hd, &mut s, 3.0).into_iter().map(r16).collect();
        let vc: Vec<f32> = rand(n * hd, &mut s, 3.0).into_iter().map(r16).collect();
        let (qb, kb, vb) = (common::up(g, &q), common::up(g, &kc), common::up(g, &vc));
        let ob = g.zeros::<f32>(nt * nh * hd).unwrap();
        g.nemo_attn_chunk(qb.addr(), kb.addr(), vb.addr(), ob.addr(), p0, nt, nh, hd, 1.0 / (hd as f32).sqrt()).unwrap();
        let got: Vec<f32> = common::down(g, &ob);
        let mut want = vec![0f32; nt * nh * hd];
        for t in 0..nt {
            let nk = p0 + t + 1;
            for h in 0..nh {
                let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = (0..nk).map(|j| qh.iter().zip(&kc[j * hd..(j + 1) * hd]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for x in p.iter_mut() { *x = (*x - mx).exp(); z += *x; }
                for (j, x) in p.iter().enumerate() {
                    let w = x / z;
                    for d in 0..hd { want[(t * nh + h) * hd + d] += w * vc[j * hd + d]; }
                }
            }
        }
        let e = rel(&got, &want);
        eprintln!("nemo_attn_chunk p0={p0} nt={nt}: rel err {e:e}");
        assert!(e < 1e-4, "nemo_attn_chunk p0={p0} nt={nt} rel err {e:e}");
    }
    }
}

/// A chunk of the recurrent layer (`nemo_conv_chunk`, `nemo_conv_state`, `nemo_gdp_scan`) against the host's per-token code of
/// `NemoModel::gdp`, over two chunks so that the conv state and the delta-net state carry over.
#[test]
fn nemo_gdp_chunk_matches_host() {
    for (name, gpu) in common::backends() {
        eprintln!("testing {name} recurrent scan");
        check_gdp(&*gpu);
    }
}

fn check_gdp(g: &dyn Backend) {
    let (h, dk, dv, r, eps) = (4usize, 128usize, 64usize, 3usize, 1e-5f32);
    let ch = h * (dk + r * (dk + dv));
    let mut s = 21;
    let (w, a, dtb, norm) = (rand(ch * 4, &mut s, 0.7), rand(h, &mut s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>(), rand(h, &mut s, 0.5), rand(h * dv, &mut s, 1.0));
    let (wb, ab, dtbb, nb) = (common::up(g, &w), common::up(g, &a), common::up(g, &dtb), common::up(g, &norm));
    let (cb, sb) = (g.zeros::<f32>(3 * ch).unwrap(), g.zeros::<f32>(h * dv * dk).unwrap());
    let (mut hc, mut hs) = (vec![0f32; 3 * ch], vec![0f32; h * dv * dk]);
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    for nt in [37usize, 5, 1, 2] {
        let (qkv, al, be, gt) = (rand(nt * ch, &mut s, 2.0), rand(nt * h, &mut s, 1.0), rand(nt * r * h, &mut s, 2.0), rand(nt * h * dv, &mut s, 2.0));
        let (qb, alb, beb, gtb) = (common::up(g, &qkv), common::up(g, &al), common::up(g, &be), common::up(g, &gt));
        let (mb, ob) = (g.zeros::<f32>(nt * ch).unwrap(), g.zeros::<f32>(nt * h * dv).unwrap());
        if nt == 1 {
            g.conv_silu(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, 4, 0, 1e-6).unwrap();
            g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        } else {
            g.nemo_conv_chunk(qb.addr(), cb.addr(), wb.addr(), mb.addr(), ch, nt, h * (1 + r)).unwrap();
            g.nemo_conv_state(qb.addr(), cb.addr(), ch, nt).unwrap();
            g.nemo_gdp_scan(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, nt, ch, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
        }
        // Host: conv, l2 norm of q and the k updates, then the core per token.
        let inp: Vec<f32> = hc.iter().chain(&qkv).copied().collect();
        let mut mixed = vec![0f32; nt * ch];
        for t in 0..nt { for c in 0..ch {
            mixed[t * ch + c] = silu((0..4).map(|j| w[c * 4 + j] * inp[(t + j) * ch + c]).sum());
        } }
        hc = inp[nt * ch..].to_vec();
        for t in 0..nt { for v in 0..=r { for hd in 0..h {
            let at = t * ch + v * h * dk + hd * dk;
            let inv = 1.0 / (mixed[at..at + dk].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            for x in &mut mixed[at..at + dk] { *x *= inv; }
        } } }
        let mut want = vec![0f32; nt * h * dv];
        for t in 0..nt { for hd in 0..h {
            let e = { let x = al[t * h + hd] + dtb[hd]; (if x > 20.0 { x } else { x.exp().ln_1p() } * a[hd]).exp() };
            let q = &mixed[t * ch + hd * dk..][..dk];
            let mut res = vec![0f32; dv];
            for j in 0..dv {
                let row = &mut hs[(hd * dv + j) * dk..][..dk];
                for x in row.iter_mut() { *x *= e; }
                for step in 0..r {
                    let k = &mixed[t * ch + h * dk + step * h * dk + hd * dk..][..dk];
                    let vv = mixed[t * ch + h * dk * (1 + r) + step * h * dv + hd * dv + j];
                    let delta = (vv - row.iter().zip(k).map(|(x, y)| x * y).sum::<f32>()) * sigm(be[(t * r + step) * h + hd]);
                    for (x, kk) in row.iter_mut().zip(k) { *x += delta * kk; }
                }
                res[j] = row.iter().zip(q).map(|(x, y)| x * y).sum::<f32>() / (dk as f32).sqrt() * silu(gt[(t * h + hd) * dv + j]);
            }
            let ms = res.iter().map(|x| x * x).sum::<f32>() / dv as f32;
            for j in 0..dv { want[(t * h + hd) * dv + j] = res[j] / (ms + eps).sqrt() * norm[hd * dv + j]; }
        } }
        let (got, gs, gc): (Vec<f32>, Vec<f32>, Vec<f32>) = (common::down(g, &ob), common::down(g, &sb), common::down(g, &cb));
        assert!(rel(&got, &want) < 1e-4, "chunk of {nt}: output rel err {:e}", rel(&got, &want));
        assert!(rel(&gs, &hs) < 1e-4, "chunk of {nt}: state rel err {:e}", rel(&gs, &hs));
        assert!(rel(&gc, &hc) < 1e-6, "chunk of {nt}: conv state rel err {:e}", rel(&gc, &hc));
    }
}

#[test]
fn nemo_relu_sqr_matches_host_with_partial_block() {
    let mut seed = 63;
    let input = rand(1031, &mut seed, 80.0);
    for (name, gpu) in common::backends() {
        for lim in [0.0f32, 16.0] {
            let buf = common::up(&*gpu, &input);
            gpu.relu_sqr(buf.addr(), input.len(), lim).unwrap();
            let got = gpu.get::<f32>(&buf, 0, input.len()).unwrap();
            for (&x, y) in input.iter().zip(got) {
                let v = if lim > 0.0 { lim * (x / lim).tanh() } else { x };
                let expected = v.max(0.0).powi(2);
                assert!((y - expected).abs() <= 2e-6 * expected.max(1.0), "{name} {x} {y} {expected}");
            }
        }
    }
}

/// Check a chunk straddling the cutoff, a non-aligned prefix and single-token
/// decode. Integer-valued projections give exact rankings including ties.
#[test]
fn nemo_sparse_keys_and_attention_match_host() {
    for (name, gpu) in common::backends_except(&["hip"]) {
        eprintln!("checking sparse attention on {name}");
        let g = &*gpu;
        for (n, nt) in [(2051usize, 6usize), (4099, 3), (8193, 1)] {
            let (nh, hd, top) = (2, 256, 2048);
            let mut keys = vec![0f32; n * 128];
            let mut queries = vec![0f32; nt * 4 * 128];
            let mut weights = vec![0f32; nt * 4];
            for j in 0..n {
                for h in 0..4 { keys[j * 128 + h * 33] = ((j * (17 + h) % 79) as f32) - 25.0; }
            }
            for t in 0..nt {
                for h in 0..4 {
                    queries[(t * 4 + h) * 128 + h * 33] = (1 + t + h) as f32;
                    weights[t * 4 + h] = if nt > 1 && t + 1 == nt { 0.0 } else { [1., -2., 3., -4.][h] };
                }
            }
            let (qb, wb, kb) = (common::up(g, &queries), common::up(g, &weights), common::up(g, &keys));
            let (scratch, ids) = (g.zeros::<u32>(nt*n).unwrap(), g.zeros::<u32>(nt*top).unwrap());
            g.nemo_select(qb.addr(), wb.addr(), kb.addr(), scratch.addr(), ids.addr(), nt, n, 0.5).unwrap();
            let selected: Vec<u32> = common::down(g, &ids);
            let mut seed = 43;
            let (q, k, v) = (rand(nt*nh*hd, &mut seed, 1.5), rand(n*hd, &mut seed, 1.5), rand(n*hd, &mut seed, 1.0));
            let k: Vec<_> = k.into_iter().map(r16).collect();
            let v: Vec<_> = v.into_iter().map(r16).collect();
            let (qdev, kdev, vdev) = (common::up(g, &q), common::up(g, &k), common::up(g, &v));
            let out = g.zeros::<f32>(q.len()).unwrap();
            let mut want = vec![0.0; q.len()];
            for t in 0..nt {
                let valid = n - nt + t + 1;
                let mut ranked: Vec<_> = (0..valid).map(|j| {
                    let s: f32 = (0..4).map(|h| {
                        let i = t * 4 + h;
                        (queries[i * 128 + h * 33] * keys[j * 128 + h * 33]).max(0.0) * weights[i] * 0.5
                    }).sum();
                    (s, j as u32)
                }).collect();
                ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut positions: Vec<_> = ranked.iter().take(top).map(|p| p.1).collect();
                positions.sort_unstable();
                let got = &selected[t*top..t*top+positions.len()];
                assert!(got == positions, "{name} n={n} t={t} first mismatch {:?}", got.iter().zip(&positions).position(|(a,b)| a != b));
                for h in 0..nh {
                    let at = (t*nh+h)*hd;
                    let scores: Vec<_> = positions.iter().map(|&j| {
                        q[at..at+hd].iter().zip(&k[j as usize*hd..]).map(|(x,y)| x*y).sum::<f32>() / 16.0
                    }).collect();
                    let max = scores.iter().copied().fold(f32::MIN, f32::max);
                    let z: f32 = scores.iter().map(|s| (s-max).exp()).sum();
                    for (&j, score) in positions.iter().zip(scores) {
                        let prob = (score-max).exp()/z;
                        for d in 0..hd { want[at+d] += prob*v[j as usize*hd+d]; }
                    }
                }
            }
            g.nemo_attend(qdev.addr(), kdev.addr(), vdev.addr(), ids.addr(), out.addr(), n-nt, nt, nh, 1.0/16.0).unwrap();
            let got: Vec<f32> = common::down(g, &out);
            if g.name() == "vulkan" {
                let pack = |x: &[f32]| common::up(g, &x.iter().map(|&v| f16::from_f32(v).to_bits()).collect::<Vec<_>>());
                let (kh, vh) = (pack(&k), pack(&v));
                g.nemo_attend_half(qdev.addr(), kh.addr(), vh.addr(), ids.addr(), out.addr(), n-nt, nt, nh, 1.0/16.0).unwrap();
                assert!(rel(&common::down::<f32>(g, &out), &want) < 1e-4);
            }
            let err = rel(&got, &want);
            eprintln!("{name} n={n} nt={nt} relative error {err:e}");
            assert!(err < 1e-4);
        }
    }
}

#[test]
fn nemo_half_selection_full_context() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let n = 262144usize;
    let mut keys = vec![0u16; n * 128];
    // Exactly 2047 high scores and a tie at the cutoff, including the final key.
    for j in n-2047..n { keys[j * 128] = f16::from_f32(1.0).to_bits(); }
    let kb = common::up(g, &keys);
    let qb = common::up(g, &[1f32; 512]);
    let wb = common::up(g, &[1f32, 0., 0., 0.]);
    let scratch = g.zeros::<u32>(n + 65538).unwrap();
    let ids = g.zeros::<u32>(2048).unwrap();
    g.nemo_select_half(qb.addr(), wb.addr(), kb.addr(), scratch.addr(), ids.addr(), 1, n, 0.5).unwrap();
    let got: Vec<u32> = common::down(g, &ids);
    assert_eq!(got[0], 0);
    assert_eq!(got[1..], ((n-2047) as u32..n as u32).collect::<Vec<_>>());
}

#[test]
fn nemo_parallel_radix_matches_serial() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let n = 65539;
    let mut seed = 41;
    let keys: Vec<_> = rand(n*128, &mut seed, 1.0).into_iter().map(r16).collect();
    let kb = common::up(g, &keys);
    let kh = common::up(g, &keys.iter().map(|&x| f16::from_f32(x).to_bits()).collect::<Vec<_>>());
    let qb = common::up(g, &rand(512, &mut seed, 1.0));
    let scratch = g.zeros::<u32>(n+65538).unwrap();
    let ids = g.zeros::<u32>(2048).unwrap();
    for weights in [[1f32, -0.5, 0.7, 0.6], [0.; 4], [-1.; 4]] {
        let w = common::up(g, &weights);
        g.nemo_select(qb.addr(), w.addr(), kb.addr(), scratch.addr(), ids.addr(), 1, n, 0.5).unwrap();
        let want: Vec<u32> = common::down(g, &ids);
        g.nemo_select_half(qb.addr(), w.addr(), kh.addr(), scratch.addr(), ids.addr(), 1, n, 0.5).unwrap();
        assert_eq!(common::down::<u32>(g, &ids), want);
    }
}

#[test]
fn nemo_split_matches_dense_and_indexed_attention() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (nh, hd, mut seed) = (16, 256, 83);
    let q = common::up(g, &rand(nh*hd, &mut seed, 2.0));
    let pack = |x: Vec<f32>| common::up(g, &x.into_iter().map(|v| f16::from_f32(v).to_bits()).collect::<Vec<_>>());
    let k = pack(rand(4096*hd, &mut seed, 3.0));
    let v = pack(rand(4096*hd, &mut seed, 2.0));
    let ids = common::up(g, &(0..2048u32).map(|i| 2*i+1).collect::<Vec<_>>());
    let tmp = g.zeros::<f32>(nh*32*260).unwrap();
    let out = g.zeros::<f32>(nh*hd).unwrap();
    for (n, index) in [(256,0), (257,0), (1099,0), (2047,0), (2048,0), (2048,ids.addr())] {
        if index == 0 {
            g.nemo_attn_half(q.addr(), k.addr(), v.addr(), out.addr(), n, hd, nh, 0.0625).unwrap();
        } else {
            g.nemo_attend_half(q.addr(), k.addr(), v.addr(), index, out.addr(), 4095, 1, nh, 0.0625).unwrap();
        }
        let want: Vec<f32> = common::down(g, &out);
        g.nemo_split(q.addr(), k.addr(), v.addr(), index, out.addr(), tmp.addr(), n, nh).unwrap();
        let err = rel(&common::down::<f32>(g, &out), &want);
        eprintln!("nemo_split {n} indexed={} relative error {err:e}", index!=0);
        assert!(err < 1e-5);
    }
}

#[test]
fn nemo_finish_matches_mixed_expert_sum() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut seed = 12;
    let rows = rand(768*10, &mut seed, 2.);
    let norm = rand(768, &mut seed, 1.);
    let weights = rand(10, &mut seed, 0.3);
    let order = [0u32, 4, 3, 5, 6, 8, 9, 7, 1, 2];
    let rb = common::up(g, &rows);
    let nb = common::up(g, &norm);
    let wb = common::up(g, &weights);
    let ob = common::up(g, &order);
    let out = g.zeros::<f32>(768).unwrap();
    let eps = 1e-5;
    for gpu in [1, 5, 10] {
        let mut want = vec![0f32; 768];
        for (j, &r) in order.iter().enumerate() {
            for (i, v) in want.iter_mut().enumerate() {
                let x = rows[r as usize*768 + i];
                *v = if j < gpu { weights[j].mul_add(x, *v) } else { *v + weights[j]*x };
            }
        }
        let rms = (want.iter().map(|x| x*x).sum::<f32>() / 768. + eps).sqrt();
        for (v, &n) in want.iter_mut().zip(&norm) { *v = *v / rms * n; }
        g.nemo_finish(rb.addr(), ob.addr(), wb.addr(), nb.addr(), out.addr(), gpu, eps).unwrap();
        assert!(rel(&common::down::<f32>(g, &out), &want) < 1e-5);
    }
}

#[test]
fn nemo_packed_chunk_selection_matches_individual_queries() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut seed = 49;
    for (n, nt) in [(2051usize, 9usize), (4099, 7), (65537, 33), (95843, 17), (262144, 5), (262144, 96)] {
        let q = common::up(g, &rand(nt*512, &mut seed, 1.));
        let w = common::up(g, &rand(nt*4, &mut seed, 1.));
        let k: Vec<_> = rand(n*128, &mut seed, 1.).into_iter().map(|x| half::f16::from_f32(x).to_bits()).collect();
        let k = common::up(g, &k);
        let tmp = g.zeros::<u32>(nt*n+65538).unwrap();
        let ids = g.zeros::<u32>(nt*2048).unwrap();
        let one = g.zeros::<u32>(2048).unwrap();
        let scale = 1.0 / 512f32.sqrt();
        g.nemo_select_half(q.addr(), w.addr(), k.addr(), tmp.addr(), ids.addr(), nt, n, scale).unwrap();
        let scores: Vec<u32> = common::down(g, &tmp);
        let single = g.zeros::<u32>(n+65538).unwrap();
        let actual: Vec<u32> = common::down(g, &ids);
        for i in 0..nt {
            g.nemo_select_half(q.addr()+2048*i as u64, w.addr()+16*i as u64, k.addr(), single.addr(), one.addr(), 1, n-nt+i+1, scale).unwrap();
            let expected: Vec<u32> = common::down(g, &one);
            // Check every causal score, including keys outside the top 2048.
            let reference: Vec<u32> = common::down(g, &single);
            let len = n-nt+i+1;
            let first = scores[i*n..i*n+len].iter().zip(&reference).position(|(a,b)| a != b);
            assert_eq!(first, None, "score bits differ at n={n} query={i}");
            let count = (n-nt+i+1).min(2048);
            let mismatch = actual[i*2048..i*2048+count].iter().zip(expected).filter(|(a,b)| **a != *b).count();
            assert_eq!(mismatch, 0, "n={n} query={i}");
        }
        // A tie across all eight waves must retain the earliest causal IDs.
        g.put(&vec![0f32; nt*4], &w, 0).unwrap();
        g.nemo_select_half(q.addr(), w.addr(), k.addr(), tmp.addr(), ids.addr(), nt, n, scale).unwrap();
        let tied: Vec<u32> = common::down(g, &ids);
        for (i, row) in tied.chunks_exact(2048).enumerate() {
            let count = (n-nt+i+1).min(2048);
            assert!(row[..count].iter().copied().eq(0..count as u32));
        }
    }
}

#[test]
fn nemo_prompt_residuals_match_host() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (n, nt, eps) = (3072, 257, 1e-5f32);
    let mut seed = 41;
    let mut data = |len| rand(len, &mut seed, 1.0);
    let (x, w, norm) = (data(nt*3*n), data(3), data(n));
    let (mix, wr, update, shared) = (data(9), data(3), data(nt*n), data(nt*n));
    let (wb, nb, mb, rb) = (common::up(g, &w), common::up(g, &norm), common::up(g, &mix), common::up(g, &wr));
    let (ub, sb) = (common::up(g, &update), common::up(g, &shared));
    for include_shared in [false, true] {
        let xb = common::up(g, &x);
        let out = g.zeros::<f32>(nt*n).unwrap();
        let extra = if include_shared { sb.addr() } else { 0 };
        g.nemo_prompt_write(xb.addr(), mb.addr(), rb.addr(), ub.addr(), extra, n, nt).unwrap();
        g.nemo_prompt_read(xb.addr(), wb.addr(), nb.addr(), out.addr(), n, eps, nt).unwrap();
        let got: Vec<f32> = common::down(g, &xb);
        let normalized: Vec<f32> = common::down(g, &out);
        for t in 0..nt {
            let row = &x[t*3*n..];
            let mut values = vec![0.; n];
            for i in 0..n {
                let j = t*n+i;
                let u = if include_shared { update[j] + shared[j] } else { update[j] };
                for o in 0..3 {
                    let v = mix[3*o]*row[i] + mix[3*o+1]*row[n+i] + mix[3*o+2]*row[2*n+i] + wr[o]*u;
                    assert_eq!(got[(3*t+o)*n+i], v);
                    values[i] += w[o]*v;
                }
            }
            let scale = 1. / (values.iter().map(|x| x*x).sum::<f32>() / n as f32 + eps).sqrt();
            for i in 0..n {
                assert_eq!(normalized[t*n+i], values[i]*scale*norm[i]);
            }
        }
    }
}

#[test]
fn nemo_full_prompt_tiles_match_small_tiles() {
    use rusting_strata::{backend::GpuTensor, deepseek::mat::Mat, gguf::Gguf};
    let Ok(path) = std::env::var("STRATA_TEST_TEKKEN_GGUF") else { return eprintln!("SKIP: no Nano weights") };
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let gg = Gguf::open(std::path::Path::new(&path)).unwrap();
    let mut seed = 127;
    for name in ["blk.0.attn_q.weight", "blk.3.ffn_latent_down.weight", "blk.3.ffn_up_exps.weight", "blk.3.ffn_down_exps.weight"] {
        let w = Mat::load_host(&gg, name).unwrap();
        let (rows, cols, nt) = (w.rows.min(157), w.cols, 173);
        let bytes = rows * w.ty.row_bytes(cols as u64);
        let tensor = GpuTensor::new(w.ty, rows, cols, common::up(g, &w.data[..bytes]));
        let x = common::up(g, &rand(nt*cols, &mut seed, 1.));
        let big = g.zeros::<f32>(nt*rows).unwrap();
        let small = g.zeros::<f32>(nt*rows).unwrap();
        let tiles = common::up(g, &[tensor.ptr, 128u64 << 32, tensor.ptr, 128 | (45u64 << 32)]);
        g.gemm(w.ty, rows, cols, tiles.addr(), 2, x.addr(), cols, nt, 0, big.addr(), rows, 0).unwrap();
        // Force the separate <=32 token kernel, including a partial final tile.
        for t in (0..nt).step_by(32) {
            g.gemm_dense(&tensor, (nt-t).min(32), x.addr()+(4*t*cols) as u64, cols,
                         small.addr()+(4*t*rows) as u64, rows, 0).unwrap();
        }
        let a: Vec<u32> = common::down(g, &big);
        let b: Vec<u32> = common::down(g, &small);
        assert!(a == b, "{name} {:?}: {} different elements", w.ty, a.iter().zip(b).filter(|(x,y)| **x != *y).count());
    }
}

#[test]
fn nemo_grouped_attention_preserves_per_head_results() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let (nt, nh, hd) = (9, 16, 256);
    let stride = nh*hd;
    let mut seed = 121;
    let q = common::up(g, &rand(nt*stride, &mut seed, 1.));
    let mut packed = || {
        let v = rand(4096*hd, &mut seed, 1.).into_iter().map(|x| f16::from_f32(x).to_bits()).collect::<Vec<_>>();
        common::up(g, &v)
    };
    let (k, v) = (packed(), packed());
    let ids = common::up(g, &(0..nt*2048).map(|j| (2*(j%2048)+j/2048%2) as u32).collect::<Vec<_>>());
    let all = g.zeros::<f32>(nt*stride).unwrap();
    let one = g.zeros::<f32>(nt*stride).unwrap();
    for p0 in [0, 2043, 4096] {
        g.nemo_attend_half(q.addr(), k.addr(), v.addr(), ids.addr(), all.addr(), p0, nt, nh, 0.0625).unwrap();
        for t in 0..nt {
            let at = (4*t*stride) as u64;
            g.nemo_attend_half(q.addr()+at, k.addr(), v.addr(), ids.addr()+(4*t*2048) as u64,
                               one.addr()+at, p0+t, 1, nh, 0.0625).unwrap();
        }
        let a: Vec<u32> = common::down(g, &all);
        let b: Vec<u32> = common::down(g, &one);
        assert!(a == b, "grouped attention mismatch at {p0}");
    }
}

#[test]
fn nemo_prompt_relu_hadamard_matches_separate_passes() {
    let Ok(vk) = common::vk_new() else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    let mut seed = 315;
    for (n, rows) in [(384, 33), (4096, 257)] {
        let input = rand(n*rows, &mut seed, 80.);
        let signs: Vec<_> = rand(n, &mut seed, 1.).into_iter().map(f32::signum).collect();
        let signs = common::up(g, &signs);
        for lim in [0., 16.] {
            let a = common::up(g, &input);
            let b = common::up(g, &input);
            g.relu_sqr(a.addr(), input.len(), lim).unwrap();
            g.hadamard(a.addr(), 0, signs.addr(), 0, a.addr(), n, 128, rows).unwrap();
            g.relu_hadamard(b.addr(), signs.addr(), n, 128, rows, lim).unwrap();
            let original: Vec<u32> = common::down(g, &a);
            let fused: Vec<u32> = common::down(g, &b);
            let mismatch = original.iter().zip(&fused).position(|(a,b)| a != b);
            assert_eq!(mismatch, None, "width {n}, clamp {lim}");
        }
    }
}

/// `nemo_gdp` (one token) with a value width under the 64 invocations of a head: the extra invocations must not touch
/// the next head's rows, the RMS norm or the memory after `o` and the state.
#[test]
fn nemo_gdp_narrow_value_width_matches_host() {
    for (bk, gpu) in common::backends_except(&["cuda"]) { // CUDA has no NemoChonk kernels yet
    eprintln!("backend {bk}");
    let g: &dyn Backend = &*gpu;
    let (h, dk, dv, r, eps) = (3usize, 128usize, 32usize, 3usize, 1e-5f32);
    let mut s = 33;
    let mixed = rand(h * (dk + r * (dk + dv)), &mut s, 2.0);
    let (al, be, gt) = (rand(h, &mut s, 1.0), rand(r * h, &mut s, 2.0), rand(h * dv, &mut s, 2.0));
    let (a, dtb, norm) = (rand(h, &mut s, 1.0).iter().map(|x| -x.abs() - 0.1).collect::<Vec<_>>(), rand(h, &mut s, 0.5), rand(h * dv, &mut s, 1.0));
    let st0 = rand(h * dv * dk, &mut s, 0.5);
    let pad = 64usize; // sentinel floats after the state and the output
    let mut st_in = st0.clone(); st_in.extend(vec![7.0f32; pad]);
    let o_in = vec![7.0f32; h * dv + pad];
    let (mb, alb, beb, gtb, ab, dtbb, nb) = (common::up(g, &mixed), common::up(g, &al), common::up(g, &be), common::up(g, &gt), common::up(g, &a), common::up(g, &dtb), common::up(g, &norm));
    let (sb, ob) = (common::up(g, &st_in), common::up(g, &o_in));
    g.nemo_gdp(mb.addr(), alb.addr(), beb.addr(), gtb.addr(), dtbb.addr(), ab.addr(), nb.addr(), sb.addr(), ob.addr(), h, dk, dv, r, 1.0 / (dk as f32).sqrt(), eps, None).unwrap();
    let silu = |x: f32| x / (1.0 + (-x).exp());
    let sigm = |x: f32| 1.0 / (1.0 + (-x).exp());
    let (mut hs, mut want) = (st0.clone(), vec![0f32; h * dv]);
    for hd in 0..h {
        let l2 = |at: usize| { let v = &mixed[at..at + dk]; let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt(); v.iter().map(|x| x * inv).collect::<Vec<f32>>() };
        let q = l2(hd * dk);
        let ks: Vec<Vec<f32>> = (0..r).map(|step| l2(h * dk + step * h * dk + hd * dk)).collect();
        let e = { let x = al[hd] + dtb[hd]; (if x > 20.0 { x } else { x.exp().ln_1p() } * a[hd]).exp() };
        let mut res = vec![0f32; dv];
        for j in 0..dv {
            let row = &mut hs[(hd * dv + j) * dk..][..dk];
            for x in row.iter_mut() { *x *= e; }
            for step in 0..r {
                let vv = mixed[h * dk * (1 + r) + step * h * dv + hd * dv + j];
                let delta = (vv - row.iter().zip(&ks[step]).map(|(x, y)| x * y).sum::<f32>()) * sigm(be[step * h + hd]);
                for (x, kk) in row.iter_mut().zip(&ks[step]) { *x += delta * kk; }
            }
            res[j] = row.iter().zip(&q).map(|(x, y)| x * y).sum::<f32>() / (dk as f32).sqrt() * silu(gt[hd * dv + j]);
        }
        let ms = res.iter().map(|x| x * x).sum::<f32>() / dv as f32;
        for j in 0..dv { want[hd * dv + j] = res[j] / (ms + eps).sqrt() * norm[hd * dv + j]; }
    }
    let (got_o, got_s): (Vec<f32>, Vec<f32>) = (common::down(g, &ob), common::down(g, &sb));
    assert!(rel(&got_o[..h * dv], &want) < 1e-4, "{bk}: output rel err {:e}", rel(&got_o[..h * dv], &want));
    assert!(rel(&got_s[..h * dv * dk], &hs) < 1e-4, "{bk}: state rel err {:e}", rel(&got_s[..h * dv * dk], &hs));
    assert!(got_o[h * dv..].iter().all(|&x| x == 7.0), "{bk}: wrote past the output");
    assert!(got_s[h * dv * dk..].iter().all(|&x| x == 7.0), "{bk}: wrote past the state");
    }
}
