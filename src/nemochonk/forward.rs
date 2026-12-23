//! NemoChonk forward, mirroring llama.cpp PR #35028 `src/models/nemochonk.cpp`. Trace names are its callback names
//! (`STRATA_DS_DUMP=dir` writes `l_out-N.f32` and friends in llama.cpp's layout, so they diff against
//! `llama-eval-callback` dumps). The pass is layer-major over a chunk of tokens: a weight row is read once for all of
//! them, and a routed expert once for every token that picked it.
//! Prompt chunks can offload projections, experts, recurrent state and sparse attention.
//! `forward_dev` runs one decode token with the streams on the GPU. The K/V and indexer caches
//! are f32 values rounded to f16, like llama.cpp's f16 cache.
use super::{HOUSEHOLDER, NemoConfig, RELU_CLAMP};
use crate::deepseek::mat::{Mat, matvec_rows, matvec_rows_many};
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use crate::hy4::forward::{sigmoid, silu};
use anyhow::Result;
use half::f16;
use rayon::prelude::*;

/// Weights of one residual-stream read and write.
struct Hc {
    read: Vec<f32>,
    write: Vec<f32>,
    /// `mix[out * 3 + in]`.
    mix: Vec<f32>,
}

enum Mixer<'a> {
    Gdp { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>, gate: Mat<'a>, alpha: Mat<'a>, beta: Mat<'a>,
          /// `conv[channel * 4 + tap]`.
          conv: Vec<f32>, a: Vec<f32>, dt_b: Vec<f32>, norm: Vec<f32> },
    Attn { q: Mat<'a>, k: Mat<'a>, v: Mat<'a>, o: Mat<'a>,
           idx_k: Mat<'a>, idx_q: Mat<'a>, idx_w: Mat<'a>,
           q_norm: (Vec<f32>, Vec<f32>), k_norm: (Vec<f32>, Vec<f32>) },
}

enum Ffn<'a> {
    Dense { up: Mat<'a>, down: Mat<'a> },
    Moe { read_route: Vec<f32>, pre_norm: Vec<f32>, gate_inp: Mat<'a>, bias: Vec<f32>, lat_down: Mat<'a>, lat_up: Mat<'a>,
          routed_norm: Vec<f32>, up_exps: Mat<'a>, down_exps: Mat<'a>, up_sh: Mat<'a>, down_sh: Mat<'a> },
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    hc_attn: Hc,
    mixer: Mixer<'a>,
    /// FFN norm and stream weights; None on a layer without an FFN.
    ffn: Option<(Vec<f32>, Hc, Ffn<'a>)>,
}

/// Recurrent state of one layer: the last three inputs of the conv, and the delta-net state per head.
#[derive(Default, Clone)]
pub(crate) struct Rec {
    conv: Vec<f32>,
    state: Vec<f32>,
}

/// One cached row block: legacy f32 rows, or int8 codes with an f16 scale per row
/// (`STRATA_NEMO_KV8=1`: the main K/V/indexer cache at a quarter of the RAM; the MTP
/// draft's own cache always stays f32/f16-rounded).
#[derive(Clone)]
enum KvStore {
    F32(Vec<f32>),
    F16(Vec<u16>),
    I8(Vec<u8>),
}

impl Default for KvStore {
    fn default() -> Self { KvStore::F32(vec![]) }
}

impl KvStore {
    fn new(kv8: bool) -> Self { if kv8 { KvStore::I8(vec![]) } else if std::env::var_os("STRATA_NEMO_HOST_HALF").is_some() { KvStore::F16(vec![]) } else { KvStore::F32(vec![]) } }
    fn len(&self) -> usize { match self { KvStore::F32(v) => v.len(), KvStore::F16(v) => v.len(), KvStore::I8(v) => v.len() } }
    fn truncate(&mut self, n: usize) { match self { KvStore::F32(v) => v.truncate(n), KvStore::F16(v) => v.truncate(n), KvStore::I8(v) => v.truncate(n) } }
    fn rows(&self, dim: usize) -> usize {
        match self {
            KvStore::F32(v) => v.len() / dim.max(1), KvStore::F16(v) => v.len() / dim.max(1),
            KvStore::I8(v) => v.len() / (dim + 2),
        }
    }
    fn push_row(&mut self, x: &[f32], kv8: bool) {
        match self {
            KvStore::F32(v) => v.extend_from_slice(x),
            // Both producer paths already rounded these rows to binary16.
            KvStore::F16(v) => v.extend(x.iter().map(|&x| f16::from_f32(x).to_bits())),
            KvStore::I8(v) => {
                let amax = x.iter().fold(0f32, |a, &t| a.max(t.abs()));
                let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                v.extend(x.iter().map(|&t| ((t / s).round().clamp(-127.0, 127.0) as i8) as u8));
                v.extend(f16::from_f32(s).to_bits().to_le_bytes());
            }
        }
    }
    fn row(&self, j: usize, dim: usize, kv8: bool, out: &mut [f32]) {
        match self {
            KvStore::F16(v) => for (o, &x) in out.iter_mut().zip(&v[j * dim..(j + 1) * dim]) { *o = f16::from_bits(x).to_f32(); }
            KvStore::F32(v) => out.copy_from_slice(&v[j * dim..(j + 1) * dim]),
            KvStore::I8(v) => {
                let st = dim + 2;
                let s = f16::from_bits(u16::from_le_bytes([v[j * st + dim], v[j * st + dim + 1]])).to_f32();
                for (o, &b) in out.iter_mut().zip(&v[j * st..j * st + dim]) { *o = b as i8 as f32 * s; }
            }
        }
    }
    fn dot(&self, j: usize, dim: usize, kv8: bool, q: &[f32]) -> f32 {
        match self {
            KvStore::F16(_) => dot(q, &self.half_row(j, dim)),
            KvStore::F32(v) => dot(q, &v[j * dim..(j + 1) * dim]),
            KvStore::I8(v) => {
                let st = dim + 2;
                let s = f16::from_bits(u16::from_le_bytes([v[j * st + dim], v[j * st + dim + 1]])).to_f32();
                q.iter().zip(&v[j * st..j * st + dim]).map(|(&a, &b)| a * b as i8 as f32 * s).sum()
            }
        }
    }
    fn axpy(&self, j: usize, dim: usize, kv8: bool, w: f32, out: &mut [f32]) {
        match self {
            KvStore::F16(v) => for (o, &x) in out.iter_mut().zip(&v[j * dim..(j + 1) * dim]) { *o += w * f16::from_bits(x).to_f32(); }
            KvStore::F32(v) => for (o, &t) in out.iter_mut().zip(&v[j * dim..(j + 1) * dim]) { *o += w * t; },
            KvStore::I8(v) => {
                let st = dim + 2;
                let s = f16::from_bits(u16::from_le_bytes([v[j * st + dim], v[j * st + dim + 1]])).to_f32() * w;
                for (o, &b) in out.iter_mut().zip(&v[j * st..j * st + dim]) { *o += s * b as i8 as f32; }
            }
        }
    }
    fn half_row(&self, j: usize, dim: usize) -> Vec<f32> {
        let mut row = vec![0.; dim];
        self.row(j, dim, false, &mut row);
        row
    }
    fn materialize(&self, dim: usize, kv8: bool) -> Vec<f32> {
        match self {
            KvStore::F16(v) => {
                use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
                v.reinterpret_cast::<f16>().to_f32_vec()
            }
            KvStore::F32(v) => v.clone(),
            KvStore::I8(_) => {
                let rows = self.rows(dim);
                let mut out = vec![0f32; rows * dim];
                for j in 0..rows { self.row(j, dim, kv8, &mut out[j * dim..(j + 1) * dim]); }
                out
            }
        }
    }
}

/// K, V and indexer keys of an attention layer, one row per position.
#[derive(Default, Clone)]
struct Kv {
    k: KvStore,
    v: KvStore,
    idx: KvStore,
    // Device mirror for sparse attention. Reset and device-to-host transitions
    // replace the whole Kv, so a new sequence cannot reuse stale rows.
    packed_rows: usize,
    // Prefix kept only in the device cache. Host vectors hold the new suffix.
    device_prefix: usize,
    sparse: Option<crate::deepseek::mat::dev::NemoSparse>,
}

impl Kv {
    fn new(kv8: bool) -> Self { Kv { k: KvStore::new(kv8), v: KvStore::new(kv8), idx: KvStore::new(kv8), packed_rows: 0, device_prefix: 0, sparse: None } }
}

/// GGUF addresses remain the device cache keys. When the adaptive cache
/// evicts either half of a GPU-only pair, restore both compressed matrices
/// before overwriting the first one. Partial pairs can execute on the CPU.
#[derive(Default)]
pub(crate) struct ExpertBacking {
    gpu_only: std::collections::HashMap<usize, [(usize, usize); 2]>,
    restored: std::collections::HashMap<usize, Vec<u8>>,
    pool: Vec<Vec<u8>>,
}

impl ExpertBacking {
    #[cfg(target_os = "linux")]
    fn release(&mut self, g: &Gguf, up: &[u8], down: &[u8]) -> Result<usize> {
        let pair = [up, down].map(|b| (b.as_ptr() as usize, b.len()));
        let mut bytes = 0;
        for data in [up, down] {
            let key = data.as_ptr() as usize;
            if let Some(buf) = self.restored.remove(&key) {
                if self.pool.len() < 8 { self.pool.push(buf); }
            } else {
                bytes += g.release_nemo_copy(data)?;
            }
            self.gpu_only.insert(key, pair);
        }
        Ok(bytes)
    }

    pub(crate) fn restore(&mut self, d: &crate::deepseek::mat::dev::Dev, old: usize) -> Result<()> {
        use crate::deepseek::mat::dev::gpu_of;
        let Some(pair) = self.gpu_only.get(&old).copied() else { return Ok(()) };
        for (key, len) in pair {
            let &slot = d.ex.get(&key).ok_or_else(|| anyhow::anyhow!("missing GPU expert"))?;
            let id = d.exs[slot].0;
            let t = d.tensor(id);
            anyhow::ensure!(t.bytes() == len, "expert cache size mismatch");
            let mut buf = self.pool.pop().unwrap_or_default();
            buf.resize(len, 0);
            d.parts[gpu_of(id)].be.dtoh(&crate::backend::Buf::new(t.ptr, len, ()), 0, &mut buf)?;
            self.restored.insert(key, buf);
        }
        for (key, _) in pair { self.gpu_only.remove(&key); }
        Ok(())
    }

    pub(crate) fn bytes<'b>(&'b self, data: &'b [u8]) -> &'b [u8] {
        self.restored.get(&(data.as_ptr() as usize)).map_or(data, |v| v.as_slice())
    }

    fn resolve<'b>(&'b self, m: Mat<'b>) -> Mat<'b> {
        Mat { data: self.bytes(m.data), ..m }
    }
}

pub struct NemoModel<'a> {
    pub cfg: NemoConfig,
    split: Option<(&'a Gguf, std::sync::Mutex<ExpertBacking>)>,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    head_read: Vec<f32>,
    layers: Vec<Layer<'a>>,
    rec: Vec<Rec>,
    kv: Vec<Kv>,
    draft: Option<MtpDraft<'a>>,
    /// Host K/V cache in int8 (`STRATA_NEMO_KV8=1`); the MTP draft cache always stays f32.
    kv8: bool,
    /// Hidden state (post `out_norm`) of the last forwarded position, for MTP drafting.
    pub last_hidden: Option<Vec<f32>>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// `prism.hadamard.*` of a rotated (Gyro) file: routed-expert inputs are rotated before their matvecs.
    hadamard: Option<crate::config::Hadamard>,
    /// Optional Pixtral vision projector (`--mmproj`): encodes images into token embeddings.
    vision: Option<crate::vision::VisionProjector>,
    /// Per-position input embeddings overriding `tok_embd` (the [IMG] positions of an image prompt).
    image_embeds: std::collections::BTreeMap<usize, Vec<f32>>,
    /// CUDA can keep the squared activation between GEMMs on device, with different
    /// rounding from the old host path. Choose once when loading the model.
    device_moe: bool,
    /// Device copies of the recurrent layers (`Dev::nemo_gdp_new`), None for an attention layer; empty when a decode
    /// token cannot run them on the GPU (no GPU, or a matrix is not in VRAM).
    gdev: Vec<Option<crate::deepseek::mat::dev::NemoGdp>>,
    /// Where the recurrent state is current: the host `rec` (after a CPU forward) or the device copies (after GPU tokens).
    on_device: bool,
    /// The streams, norms and caches of the all-device decode (`dev.rs`); None when an attention layer or the head is not in VRAM.
    ndev: Option<super::dev::NemoDev>,
    /// The K/V and indexer caches are current on the device (rows `0..dev_rows`) instead of in `kv`.
    kv_dev: bool,
    dev_rows: usize,
    /// `STRATA_NEMO_CHECK_DEV`: the token that is running is the host-path reference run.
    force_host: bool,
    /// Streams after each layer of the host reference token (`STRATA_NEMO_CHECK_DEV`).
    chk: Vec<Vec<f32>>,
    /// The same, right after each layer's mixer.
    chk_mid: Vec<Vec<f32>>,
    /// Heap bytes of the MXFP8 matrices (`repack_fp8`) the `Mat`s point into: read through those `Mat`s only, never
    /// through this field. Declared last, so it drops after them; a `Mat` copied out of the model must not outlive it.
    _repacked: Vec<Box<[u8]>>,
}

/// A small tensor as f32 values, read from the host map (a GPU copy of it would never be used).
fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = Mat::load_host(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for r in 0..m.rows { m.row_into(r, &mut v[r * m.cols..(r + 1) * m.cols]); }
    Ok(v)
}

/// Whether weights of type `ty` can run on `backend`. A plain matrix of F16 is converted to F32 on upload; routed
/// experts (`expert`) are handed to the GPU in their own type (resident or staged), so F16 has no kernels there.
fn gpu_ok(ty: crate::quant::GgmlType, backend: &str, expert: bool) -> bool {
    ty.gpu(backend) || ty == crate::quant::GgmlType::F16 && !expert
}

/// `Mat::load`, but a weight whose GGUF shape has trailing 1-dims (`[3072, 24, 1, 1]`) goes to VRAM too.
/// A weight type without kernels on the open backend (MXFP4 on CUDA and HIP, F16 experts) is an error: the expert paths
/// would hand it to the GPU anyway. A BF16 matrix on the FP8 grid (`repack_fp8`) is loaded as its MXFP8 repack, whose
/// bytes go to `packs`.
fn load<'a>(g: &'a Gguf, name: &str, packs: &std::cell::RefCell<Packs>) -> Result<Mat<'a>> {
    let mut m = Mat::load_host(g, name)?;
    let heap = if let Some(b) = repack_fp8(name, &m) {
        let mut p = packs.borrow_mut();
        (p.bf16, p.fp8) = (p.bf16 + m.data.len(), p.fp8 + b.len());
        // SAFETY: the box's heap bytes stay put when it moves into `NemoModel::_repacked`, which drops after every Mat
        // of the model and is never written. Their pages are never dropped either (`Dev::upload_heap` below): the CPU
        // paths read `m.data` (a matvec without a VRAM copy, `STRATA_NEMO_CHECK`).
        (m.data, m.ty) = (unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) }, crate::quant::GgmlType::MXFP8);
        p.boxes.push(b);
        true
    } else { false };
    if let Some((backend, ..)) = crate::deepseek::mat::dev_info() {
        anyhow::ensure!(gpu_ok(m.ty, backend, name.contains("_exps")),
            "{name} is {}, which has no {backend} kernels (STRATA_DS_GPU=0 runs the model on the CPU)", m.ty.name());
    }
    if !name.contains("_exps") {
        m.gpu = crate::deepseek::mat::dev::get().and_then(|d| {
            let mut d = d.lock().unwrap();
            if heap { d.upload_heap(m.data, m.ty, m.rows, m.cols, m.scale) } else { d.upload(m.data, m.ty, m.rows, m.cols, m.scale) }
        });
        if std::env::var("STRATA_NEMO_RAM").as_deref() == Ok("1") {
            anyhow::ensure!(m.gpu.is_some(), "NemoChonk: dense matrix {name} did not fit in VRAM");
        }
    }
    Ok(m)
}

/// The MXFP8 repacks of a model's load and their sizes (`load`).
#[derive(Default)]
struct Packs { boxes: Vec<Box<[u8]>>, bf16: usize, fp8: usize }

/// A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 along a row an E4M3
/// value times one power of two, as weights dequantised from block-scaled FP8 are) comes back as MXFP8: the same values
/// in 33 bytes a block instead of 64 (`quant::bf16_blocks_to_mxfp8`, exact to the bit or nothing: a matrix with a block off
/// the grid stays BF16, the check stopping at that block). Which of a file's matrices qualify is decided per matrix at load;
/// the `detail` line says how many. Only on the CPU and on Vulkan: CUDA and HIP have no MXFP8 kernels, so there the
/// matrices stay BF16. `STRATA_NEMO_NOFP8=1` turns it off.
fn repack_fp8(name: &str, m: &Mat) -> Option<Box<[u8]>> {
    use crate::quant::GgmlType;
    if m.ty != GgmlType::BF16 || m.cols % 32 != 0 || name.contains("_exps") || std::env::var_os("STRATA_NEMO_NOFP8").is_some() { return None; }
    if let Some((be, ..)) = crate::deepseek::mat::dev_info() && !GgmlType::MXFP8.gpu(be) { return None; }
    const CHUNK: usize = 1 << 16;  // values a task: 128 KiB of BF16
    let mut out = vec![0u8; m.data.len() / 64 * 33].into_boxed_slice();
    m.data.par_chunks(2 * CHUNK).zip(out.par_chunks_mut(CHUNK / 32 * 33)).all(|(s, d)| crate::quant::bf16_blocks_to_mxfp8(s, d)).then_some(out)
}

static HITS: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
static PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TAIL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WO_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static R2_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_PROJ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static M_UP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CPU_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static GPUS_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static JOIN_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ROUTE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CORE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ATT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Prompt chunks of at least this many tokens run their routed experts through `relu2_chunk`.
pub(crate) fn fast() -> bool { std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1") }

fn gpu_moe_min() -> usize { std::env::var("STRATA_NEMO_GPU_MOE_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(48) }

fn hc(g: &Gguf, il: usize, what: &str) -> Result<Hc> {
    let v = |n: &str| vec_f32(g, &format!("blk.{il}.hc_{what}_{n}.weight"));
    Ok(Hc { read: v("read")?, write: v("write")?, mix: v("mix")? })
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for (((o, x), w), b) in out.iter_mut().zip(x).zip(w).zip(b) { *o = (x - mean) * inv * w + b; }
}

/// `x / sqrt(sum x^2 + eps)`, as llama.cpp's `build_gdn_l2_norm`.
fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x { *v *= inv; }
}

// Keep the exact routing order (including ties) without sorting unused experts.
fn top_experts(probs: &[f32], bias: &[f32], used: usize) -> Vec<usize> {
    let mut ids: Vec<_> = (0..probs.len()).collect();
    let rank = |&a: &usize, &b: &usize| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])).then(a.cmp(&b));
    if used < ids.len() {
        ids.select_nth_unstable_by(used, rank);
        ids.truncate(used);
    }
    ids.sort_unstable_by(rank);
    ids
}

fn softplus(x: f32) -> f32 { if x > 20.0 { x } else { x.exp().ln_1p() } }

fn relu_sqr(x: f32) -> f32 {
    let y = (RELU_CLAMP * (x / RELU_CLAMP).tanh()).max(0.0);
    y * y
}

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

use crate::ops::{pack_heads, packed_dots, grouped_attention};

fn normalize_scores(p: &mut [f32]) {
    let mx = p.iter().cloned().fold(f32::MIN, f32::max);
    let mut z = 0f32;
    for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
    for s in p.iter_mut() { *s /= z; }
}

// Decode four cache rows at a time. Never materialize the full long-context cache.
fn half_dots<const H: usize>(
    q: &[[f32; H]], cache: &[u16], n: usize, offset: impl Fn(usize) -> usize,
    mut emit: impl FnMut(usize, [f32; H]),
) {
    use half::slice::{HalfFloatSliceExt, HalfBitsSliceExt};
    let width = q.len();
    let mut block = vec![0.; 4 * width];
    for base in (0..n).step_by(4) {
        let count = (n - base).min(4);
        for (i, dst) in block.chunks_exact_mut(width).take(count).enumerate() {
            let start = offset(base + i);
            cache[start..start + width].reinterpret_cast::<f16>().convert_to_f32_slice(dst);
        }
        packed_dots(q, count, |i| &block[i * width..(i + 1) * width], |i, row| emit(base + i, row));
    }
}

fn attend_group<const H: usize>(
    query: &[f32], out: &mut [f32], kc: &KvStore, vc: &KvStore, keys: &[u32], scale: f32,
) {
    use half::slice::{HalfFloatSliceExt, HalfBitsSliceExt};
    let width = query.len() / H;
    let offset = |i: usize| keys[i] as usize * width;
    let n = keys.len();
    match (kc, vc) {
        (KvStore::F32(k), KvStore::F32(v)) =>
            grouped_attention::<H>(query, out, k, v, n, scale, offset, normalize_scores),
        (KvStore::F16(k), KvStore::F16(v)) => {
            let packed = pack_heads::<H>(query, width);
            let mut scores = vec![0.; H * n];
            half_dots(&packed, k, n, offset, |i, row| {
                for (h, s) in row.into_iter().enumerate() { scores[h * n + i] = s * scale; }
            });
            for row in scores.chunks_exact_mut(n) { normalize_scores(row); }
            let mut value = vec![0.; width];
            for i in 0..n {
                let start = offset(i);
                v[start..start + width].reinterpret_cast::<f16>().convert_to_f32_slice(&mut value);
                for (h, row) in out.chunks_exact_mut(width).enumerate() {
                    let w = scores[h * n + i];
                    for (x, y) in row.iter_mut().zip(&value) { *x += w * y; }
                }
            }
        }
        _ => unreachable!("grouped attention requires matching float caches"),
    }
}

fn rows_of(v: &[Vec<f32>]) -> Vec<&[f32]> { v.iter().map(|x| x.as_slice()).collect() }

/// Several matrices, each on its own activations: one GPU round trip when they are all in VRAM. One flat,
/// token-major vector per matrix.
fn proj_x(jobs: &[(&Mat, &[&[f32]])]) -> Vec<Vec<f32>> {
    let mut x = Vec::new();
    for (_, xs) in jobs { for r in *xs { x.extend_from_slice(r); } }
    let y = matvec_rows_many(&jobs.iter().map(|(m, xs)| (**m, xs.len())).collect::<Vec<_>>(), &x);
    let mut at = 0;
    jobs.iter().map(|(m, xs)| { at += xs.len() * m.rows; y[at - xs.len() * m.rows..at].to_vec() }).collect()
}

/// Several matrices applied to the same activations.
fn proj(ms: &[&Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() > 4 && fast() && let Some(d) = crate::deepseek::mat::dev::get()
        && let Some(y) = d.lock().unwrap().nemo_project(ms, xs) { return y; }
    proj_x(&ms.iter().map(|m| (*m, xs)).collect::<Vec<_>>())
}

// Append prompt projections directly to the binary16 cache. The legacy
// path rounds to f16, expands to f32 and then packs the same values again.
fn pack_prompt_kv(k: &mut Vec<u16>, v: &mut Vec<u16>, idx: &mut Vec<u16>,
                  kp: &[f32], vp: &[f32], ik: &[f32], norm: &(Vec<f32>, Vec<f32>), eps: f32) {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
    fn append(dst: &mut Vec<u16>, src: &[f32]) {
        let start = dst.len();
        dst.resize(start + src.len(), 0);
        dst[start..].reinterpret_cast_mut::<f16>().convert_from_f32_slice(src);
    }
    append(k, kp);
    append(v, vp);
    let id = norm.0.len();
    let start = idx.len();
    idx.resize(start + ik.len(), 0);
    idx[start..].par_chunks_mut(id).zip(ik.par_chunks(id))
        .for_each_init(|| vec![0.; id], |tmp, (dst, row)| {
            layer_norm(row, &norm.0, &norm.1, eps, tmp);
            dst.reinterpret_cast_mut::<f16>().convert_from_f32_slice(tmp);
        });
}

// Keep full GPU batches where sparse attention costs most. After two
// full chunks (the dense attention region), shorten a few earlier batches
// by at most 128 rows. The remaining length is a multiple of the chunk.
// The caller only uses this for fresh long prompts with 1024-row chunks.
fn balanced_prefix(len: usize) -> impl Iterator<Item = usize> {
    let slack = (1024 - len % 1024) % 1024;
    let count = if slack == 0 { 0 } else { 2 + slack.div_ceil(128) };
    (0..count).map(move |i| {
        if i < 2 { 1024 } else { 1024 - (slack - (i-2)*128).min(128) }
    })
}

fn round_f16(x: &[f32]) -> impl Iterator<Item = f32> + '_ { x.iter().map(|&v| f16::from_f32(v).to_f32()) }

/// The MTP draft block (`blk.40` of the separate MTP GGUF): eh_proj over concat(enorm(tok_embd),
/// hnorm(hidden)), one MQA+MoE layer, shared_head_norm, then the trunk's output head.
pub struct MtpDraft<'a> {
    eh_proj: Mat<'a>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_head_norm: Vec<f32>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    pre_exp_norm: Vec<f32>,
    routed_norm: Vec<f32>,
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    o: Mat<'a>,
    idx_k: Mat<'a>,
    idx_q: Mat<'a>,
    idx_w: Mat<'a>,
    k_norm: (Vec<f32>, Vec<f32>),
    q_norm: (Vec<f32>, Vec<f32>),
    gate_inp: Mat<'a>,
    bias: Vec<f32>,
    lat_down: Mat<'a>,
    lat_up: Mat<'a>,
    up_exps: Mat<'a>,
    down_exps: Mat<'a>,
    up_sh: Mat<'a>,
    down_sh: Mat<'a>,
    kv_k: Vec<f32>,
    kv_v: Vec<f32>,
    kv_idx: Vec<f32>,
    _boxes: Vec<Box<[u8]>>,
    _g: &'a Gguf,
}

/// The draft block's attention for one token: appends its K/V and indexer key, attends over the
/// selected keys (all of them while the draft context is no longer than `idx_top_k`).
fn draft_attn(d: &mut MtpDraft, cfg: &NemoConfig, x: &[f32]) -> Vec<f32> {
    let (nh, hd, ih, id) = (cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_dim);
    let qp = matvec_rows(&d.q, &[x]);
    let kp = matvec_rows(&d.k, &[x]);
    let vp = matvec_rows(&d.v, &[x]);
    let ik = matvec_rows(&d.idx_k, &[x]);
    let mut nk = vec![0f32; id];
    layer_norm(&ik, &d.k_norm.0, &d.k_norm.1, cfg.norm_eps, &mut nk);
    d.kv_idx.extend(round_f16(&nk));
    d.kv_k.extend(round_f16(&kp));
    d.kv_v.extend(round_f16(&vp));
    let n_kv = d.kv_k.len() / hd;
    let keys: Vec<usize> = if n_kv > cfg.idx_top_k {
        let mut qn = vec![0f32; x.len()];
        layer_norm(x, &d.q_norm.0, &d.q_norm.1, cfg.norm_eps, &mut qn);
        let iq = matvec_rows(&d.idx_q, &[&qn]);
        let iw = matvec_rows(&d.idx_w, &[x]);
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        let mut scored: Vec<(f32, u32)> = (0..n_kv).map(|pp| {
            let key = &d.kv_idx[pp * id..(pp + 1) * id];
            let s: f32 = (0..ih).map(|h| dot(&iq[h * id..(h + 1) * id], key).max(0.0) * iw[h] * wscale).sum();
            (s, pp as u32)
        }).collect();
        scored.select_nth_unstable_by(cfg.idx_top_k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(cfg.idx_top_k);
        let mut ks: Vec<usize> = scored.into_iter().map(|s| s.1 as usize).collect();
        ks.sort_unstable();
        ks
    } else { (0..n_kv).collect() };
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0f32; nh * hd];
    for h in 0..nh {
        let qh = &qp[h * hd..(h + 1) * hd];
        let mut sc: Vec<f32> = keys.iter().map(|&j| dot(qh, &d.kv_k[j * hd..(j + 1) * hd]) * scale).collect();
        let mx = sc.iter().cloned().fold(f32::MIN, f32::max);
        let mut z = 0f32;
        for s in sc.iter_mut() { *s = (*s - mx).exp(); z += *s; }
        for (idx, &j) in keys.iter().enumerate() {
            let w = sc[idx] / z;
            for c in 0..hd { out[h * hd + c] += w * d.kv_v[j * hd + c]; }
        }
    }
    matvec_rows(&d.o, &[&out])
}

/// The draft block's latent MoE for one token (mirrors the trunk `moe` decode path).
fn draft_moe(d: &MtpDraft, cfg: &NemoConfig, cur2: &[f32], routed: &[f32]) -> Vec<f32> {
    let lg = matvec_rows(&d.gate_inp, &[routed]);
    let probs: Vec<f32> = lg.iter().map(|&x| sigmoid(x)).collect();
    let idx = top_experts(&probs, &d.bias, cfg.n_used);
    let mut w: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
    if cfg.weights_norm {
        let sum = w.iter().sum::<f32>().max(6.103515625e-5);
        for x in &mut w { *x /= sum; }
    }
    for x in &mut w { *x *= cfg.weights_scale; }
    let lat = matvec_rows(&d.lat_down, &[routed]);
    let mut sum = vec![0f32; cfg.latent];
    for (ui, &e) in idx.iter().enumerate() {
        let up = d.up_exps.expert_host(e, cfg.n_expert);
        let down = d.down_exps.expert_host(e, cfg.n_expert);
        let mut y = matvec_rows(&up, &[&lat]);
        y.iter_mut().for_each(|v| *v = relu_sqr(*v));
        let o = matvec_rows(&down, &[&y]);
        for (a, b) in sum.iter_mut().zip(&o) { *a += w[ui] * b; }
    }
    let mut latent = vec![0f32; cfg.latent];
    rms_norm_w(&sum, &d.routed_norm, cfg.eps, &mut latent);
    let mut out = matvec_rows(&d.lat_up, &[&latent]);
    let mut sh = matvec_rows(&d.up_sh, &[cur2]);
    sh.iter_mut().for_each(|v| *v = relu_sqr(*v));
    let sho = matvec_rows(&d.down_sh, &[&sh]);
    for (a, b) in out.iter_mut().zip(&sho) { *a += b; }
    out
}

impl<'a> NemoModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = NemoConfig::from_gguf(g)?;
        // `Mat::load` puts a matrix in VRAM when the GPU path is open (STRATA_DS_GPU=1); the routed experts stay mapped.
        let packs = std::cell::RefCell::new(Packs::default());
        let t0 = std::time::Instant::now();
        let m = |il: usize, n: &str| load(g, &format!("blk.{il}.{n}.weight"), &packs);
        let v = |il: usize, n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let mixer = if cfg.recurrent(il) {
                Mixer::Gdp {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?, gate: m(il, "attn_gate")?,
                    alpha: m(il, "ssm_alpha")?, beta: m(il, "ssm_beta")?,
                    conv: v(il, "ssm_conv1d.weight")?, a: v(il, "ssm_a.weight")?, dt_b: v(il, "ssm_dt.bias")?, norm: v(il, "ssm_norm.weight")?,
                }
            } else {
                Mixer::Attn {
                    q: m(il, "attn_q")?, k: m(il, "attn_k")?, v: m(il, "attn_v")?, o: m(il, "attn_output")?,
                    idx_k: m(il, "indexer.attn_k")?, idx_q: m(il, "indexer.attn_q_b")?, idx_w: m(il, "indexer.proj")?,
                    q_norm: (v(il, "indexer.q_norm.weight")?, v(il, "indexer.q_norm.bias")?),
                    k_norm: (v(il, "indexer.k_norm.weight")?, v(il, "indexer.k_norm.bias")?),
                }
            };
            let ffn = if cfg.n_ff_exp[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Moe {
                    read_route: v(il, "hc_moe_read.weight")?, pre_norm: v(il, "ffn_pre_exp_norm.weight")?,
                    gate_inp: m(il, "ffn_gate_inp")?, bias: v(il, "exp_probs_b.bias")?,
                    lat_down: m(il, "ffn_latent_down")?, lat_up: m(il, "ffn_latent_up")?, routed_norm: v(il, "ffn_routed_norm.weight")?,
                    up_exps: m(il, "ffn_up_exps")?, down_exps: m(il, "ffn_down_exps")?,
                    up_sh: m(il, "ffn_up_shexp")?, down_sh: m(il, "ffn_down_shexp")?,
                }))
            } else if cfg.n_ff[il] > 0 {
                Some((v(il, "ffn_norm.weight")?, hc(g, il, "ffn")?, Ffn::Dense { up: m(il, "ffn_up")?, down: m(il, "ffn_down")? }))
            } else {
                None
            };
            layers.push(Layer { attn_norm: v(il, "attn_norm.weight")?, hc_attn: hc(g, il, "attn")?, mixer, ffn });
        }
        let channels = cfg.n_group * (cfg.d_state + HOUSEHOLDER * (cfg.d_state + cfg.d_value));
        let rec = (0..cfg.n_layer).map(|il| if cfg.recurrent(il) {
            Rec { conv: vec![0.0; (cfg.d_conv - 1) * channels], state: vec![0.0; cfg.n_group * cfg.d_value * cfg.d_state] }
        } else { Rec::default() }).collect();
        let out_w = load(g, "output.weight", &packs)?;
        let packs = packs.into_inner();
        if !packs.boxes.is_empty() {
            crate::detail!("nemochonk: {} BF16 matrices on the FP8 grid repacked as MXFP8: {:.2} GB -> {:.2} GB, load {:.1} s",
                packs.boxes.len(), packs.bf16 as f64 / 1e9, packs.fp8 as f64 / 1e9, t0.elapsed().as_secs_f64());
        }
        let kv8 = std::env::var_os("STRATA_NEMO_KV8").is_some_and(|v| v != "0");
        Ok(NemoModel {
            last_hidden: None,
            split: None,
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            head_read: vec_f32(g, "hc_head_read.weight")?,
            kv: vec![Kv::new(kv8); cfg.n_layer],
            rec,
            layers,
            cfg,
            toks: vec![],
            trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            hadamard: crate::config::Hadamard::from_gguf(g)?,
            draft: None,
            kv8,
            vision: None,
            image_embeds: Default::default(),
            device_moe: crate::deepseek::mat::dev_info().is_some_and(|(backend, ..)| {
                backend != "cuda" || fast() || std::env::var("STRATA_NEMO_CUDA_MOE").as_deref() == Ok("1")
            }),
            gdev: vec![],
            on_device: false,
            ndev: None,
            kv_dev: false,
            dev_rows: 0,
            force_host: false,
            chk: vec![],
            chk_mid: vec![],
            _repacked: packs.boxes,
        })
    }

    /// One prompt boundary for tool clients that drop reasoning or reformat
    /// calls. Only recurrent state needs copying. Device KV is append-only.
    pub(super) fn turn_boundary(&mut self) -> Option<(usize, Vec<Rec>)> {
        if self.ndev.is_none() || self.draft.is_some() || !self.on_device || self.kv8
            || self.toks.is_empty() { return None; }
        self.rec_to_host();
        // Reading back the recurrent layers left the same state on device.
        self.on_device = true;
        Some((self.toks.len(), self.rec.clone()))
    }

    pub(super) fn reuse_boundary(&mut self, ids: &[u32], boundary: Option<(usize, Vec<Rec>)>) -> usize {
        let Some((n, rec)) = boundary else { return 0 };
        if !self.kv_dev || self.dev_rows != self.toks.len() || n > self.dev_rows
            || n >= ids.len() || !ids.starts_with(&self.toks[..n]) { return 0; }
        self.rec = rec;
        self.on_device = false;
        self.toks.truncate(n);
        self.dev_rows = n;
        self.last_hidden = None;
        n
    }

    /// Snapshot of the host state for speculative rollback: recurrent state clone, K/V lengths, fed-token count.
    pub fn snapshot(&mut self) -> (Vec<Rec>, Vec<(usize, usize, usize)>, usize) {
        self.rec_to_host();
        self.kv_to_host();
        self.restore_prefixes();
        (self.rec.clone(), self.kv.iter().map(|k| (k.k.len(), k.v.len(), k.idx.len())).collect(), self.toks.len())
    }

    /// Restore a `snapshot`: truncate K/V (append-only) and drop device sparse mirrors (they rebuild lazily).
    pub fn restore(&mut self, snap: (Vec<Rec>, Vec<(usize, usize, usize)>, usize)) {
        let (rec, kv, nt) = snap;
        self.restore_prefixes();
        self.rec = rec;
        for (k, (kl, vl, il)) in self.kv.iter_mut().zip(&kv) {
            k.k.truncate(*kl); k.v.truncate(*vl); k.idx.truncate(*il); k.sparse = None; k.packed_rows = 0;
        }
        self.toks.truncate(nt);
        self.last_hidden = None;
        self.on_device = false;
        self.kv_dev = false;
        self.dev_rows = 0;
        self.image_embeds.clear();
    }

    pub fn set_force_host(&mut self, b: bool) { self.force_host = b; }

    /// Load the MTP draft head (`blk.40` of the separate MTP GGUF) for speculative decoding.
    pub fn load_mtp(&mut self, g: &'a Gguf) -> Result<()> {
        let packs = std::cell::RefCell::new(Packs::default());
        let ld = |n: &str| load(g, n, &packs);
        let vf = |n: &str| vec_f32(g, n);
        self.draft = Some(MtpDraft {
            eh_proj: ld("blk.40.nextn.eh_proj.weight")?,
            enorm: vf("blk.40.nextn.enorm.weight")?,
            hnorm: vf("blk.40.nextn.hnorm.weight")?,
            shared_head_norm: vf("blk.40.nextn.shared_head_norm.weight")?,
            attn_norm: vf("blk.40.attn_norm.weight")?,
            ffn_norm: vf("blk.40.ffn_norm.weight")?,
            pre_exp_norm: vf("blk.40.ffn_pre_exp_norm.weight")?,
            routed_norm: vf("blk.40.ffn_routed_norm.weight")?,
            q: ld("blk.40.attn_q.weight")?,
            k: ld("blk.40.attn_k.weight")?,
            v: ld("blk.40.attn_v.weight")?,
            o: ld("blk.40.attn_output.weight")?,
            idx_k: ld("blk.40.indexer.attn_k.weight")?,
            idx_q: ld("blk.40.indexer.attn_q_b.weight")?,
            idx_w: ld("blk.40.indexer.proj.weight")?,
            k_norm: (vf("blk.40.indexer.k_norm.weight")?, vf("blk.40.indexer.k_norm.bias")?),
            q_norm: (vf("blk.40.indexer.q_norm.weight")?, vf("blk.40.indexer.q_norm.bias")?),
            gate_inp: ld("blk.40.ffn_gate_inp.weight")?,
            bias: vf("blk.40.exp_probs_b.bias")?,
            lat_down: ld("blk.40.ffn_latent_down.weight")?,
            lat_up: ld("blk.40.ffn_latent_up.weight")?,
            up_exps: ld("blk.40.ffn_up_exps.weight")?,
            down_exps: ld("blk.40.ffn_down_exps.weight")?,
            up_sh: ld("blk.40.ffn_up_shexp.weight")?,
            down_sh: ld("blk.40.ffn_down_shexp.weight")?,
            kv_k: vec![], kv_v: vec![], kv_idx: vec![],
            _boxes: packs.into_inner().boxes,
            _g: g,
        });
        Ok(())
    }

    pub fn has_mtp(&self) -> bool { self.draft.is_some() }

    pub fn mtp_snapshot(&self) -> (usize, usize, usize) {
        let d = self.draft.as_ref().expect("mtp draft");
        (d.kv_k.len(), d.kv_v.len(), d.kv_idx.len())
    }

    /// Release host copies of complete pairs after warm-up. Other experts and embeddings
    /// retain their private copies, including partially uploaded pairs.
    #[cfg(target_os = "linux")]
    pub(super) fn split_residency(&mut self, g: &'a Gguf) -> Result<()> {
        anyhow::ensure!(std::env::var("STRATA_NEMO_RAM").as_deref() == Ok("1"),
            "STRATA_NEMO_SPLIT requires STRATA_NEMO_RAM=1");
        let dev = crate::deepseek::mat::dev::get().ok_or_else(|| anyhow::anyhow!("split residency requires GPU"))?;
        let d = dev.lock().unwrap();
        let mut backing = ExpertBacking::default();
        let mut released = 0;
        let mut pairs = 0;
        for layer in &self.layers {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &layer.ffn else { continue };
            for e in 0..self.cfg.n_expert {
                let up = up_exps.expert_host(e, self.cfg.n_expert);
                let down = down_exps.expert_host(e, self.cfg.n_expert);
                if d.resident(up.data) && d.resident(down.data) {
                    released += backing.release(g, up.data, down.data)?;
                    pairs += 1;
                }
            }
        }
        anyhow::ensure!(released > 0, "no complete GPU expert pairs after warm-up");
        self.split = Some((g, std::sync::Mutex::new(backing)));
        crate::say!("NemoChonk: {pairs} adaptive GPU pairs, released {} MiB duplicate host pages", released >> 20);
        Ok(())
    }

    /// Fault in routed weights before serving, skipping pairs already cached on the GPU.
    pub(super) fn warm_experts(&self) {
        Self::touch_experts(self.host_experts(false));
    }

    fn host_experts(&self, include_resident: bool) -> Vec<&'a [u8]> {
        let Some(dev) = crate::deepseek::mat::dev::get() else { return vec![] };
        let mut weights = Vec::new();
        for layer in &self.layers {
            let Some((_, _, Ffn::Moe { up_exps, down_exps, .. })) = &layer.ffn else { continue };
            let ne = self.cfg.n_expert;
            let missing: Vec<_> = {
                let d = dev.lock().unwrap();
                (0..ne).filter(|&e| include_resident || !d.resident(up_exps.expert_host(e, ne).data)
                    || !d.resident(down_exps.expert_host(e, ne).data)).collect()
            };
            for mat in [up_exps, down_exps] {
                for &e in &missing {
                    weights.push(mat.expert_host(e, ne).data);
                }
            }
        }
        weights
    }

    fn touch_experts(weights: Vec<&[u8]>) {
        let mut bytes = 0usize;
        for data in weights {
            for page in data.chunks(4096) { std::hint::black_box(page[0]); }
            bytes += data.len();
        }
        crate::say!("NemoChonk warmed {} MiB of routed weights", bytes >> 20);
    }

    pub fn mtp_truncate(&mut self, snap: (usize, usize, usize)) {
        let d = self.draft.as_mut().expect("mtp draft");
        d.kv_k.truncate(snap.0);
        d.kv_v.truncate(snap.1);
        d.kv_idx.truncate(snap.2);
    }

    /// One MTP draft step: (`tok` at the previous position, main hidden there) -> (next-token logits, draft hidden).
    pub fn mtp_step(&mut self, tok: u32, hidden: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let eps = self.cfg.eps;
        let n = self.cfg.n_embd;
        let mut e = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut e);
        let hout = {
            let d = self.draft.as_mut().expect("mtp draft loaded");
            let mut en = vec![0f32; n];
            rms_norm_w(&e, &d.enorm, eps, &mut en);
            let mut hn = vec![0f32; n];
            rms_norm_w(hidden, &d.hnorm, eps, &mut hn);
            let mut cat = en;
            cat.extend_from_slice(&hn);
            let x = matvec_rows(&d.eh_proj, &[&cat]);
            let mut cur = vec![0f32; n];
            rms_norm_w(&x, &d.attn_norm, eps, &mut cur);
            let att = draft_attn(d, &self.cfg, &cur);
            let mut res = x.clone();
            for (a, b) in res.iter_mut().zip(&att) { *a += b; }
            let mut cur2 = vec![0f32; n];
            rms_norm_w(&res, &d.ffn_norm, eps, &mut cur2);
            let mut routed = vec![0f32; n];
            rms_norm_w(&x, &d.pre_exp_norm, eps, &mut routed);
            let mo = draft_moe(d, &self.cfg, &cur2, &routed);
            for (a, b) in res.iter_mut().zip(&mo) { *a += b; }
            let mut hout = vec![0f32; n];
            rms_norm_w(&res, &d.shared_head_norm, eps, &mut hout);
            hout
        };
        let logits = matvec_rows(&self.out_w, &[&hout]);
        (logits, hout)
    }
    pub fn force_host(&self) -> bool { self.force_host }

    pub fn reset(&mut self) {
        for r in &mut self.rec { r.conv.fill(0.0); r.state.fill(0.0); }
        self.on_device = false;
        self.kv_dev = false;
        self.dev_rows = 0;
        for k in &mut self.kv { *k = Kv::new(self.kv8); }
        if let Some(d) = &mut self.draft { d.kv_k.clear(); d.kv_v.clear(); d.kv_idx.clear(); }
        self.last_hidden = None;
        self.toks.clear();
    }

    /// Dump or print `v`, token-major (`llama.cpp` layout), when tracing is on.
    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP") {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    fn dumping(&self) -> bool { self.trace || std::env::var_os("STRATA_DS_DUMP").is_some() }

    /// A block's input: the streams weighted by `w`, then RMS-normed with `norm`.
    fn read(&self, xs: &[Vec<f32>], w: &[f32], norm: &[f32]) -> Vec<Vec<f32>> {
        let n = self.cfg.n_embd;
        xs.par_iter().map(|x| {
            let (a, bc) = x.split_at(n);
            let (b, c) = bc.split_at(n);
            let [wa, wb, wc] = [w[0], w[1], w[2]];
            let mut out: Vec<f32> = a.iter().zip(b).zip(c)
                .map(|((&a, &b), &c)| wa * a + wb * b + wc * c).collect();
            // Keep the RMS reduction in the original order, normalize in place.
            let ms = out.iter().map(|x| x * x).sum::<f32>() / n as f32;
            let scale = 1.0 / (ms + self.cfg.eps).sqrt();
            for (v, &w) in out.iter_mut().zip(norm) { *v = (*v * scale) * w; }
            out
        }).collect()
    }

    /// A block's output goes back: the streams are mixed, and each gets `write[s]` times the update.
    fn write(&self, xs: &mut [Vec<f32>], h: &Hc, upd: &[Vec<f32>]) {
        let n = self.cfg.n_embd;
        xs.par_iter_mut().zip(upd).for_each(|(x, u)| {
            // The three outputs depend only on the same input channel.
            // Read all three scalars before overwriting any of them.
            let (a, bc) = x.split_at_mut(n);
            let (b, c) = bc.split_at_mut(n);
            let m = &h.mix;
            let w = &h.write;
            for (((x, y), z), &v) in a.iter_mut().zip(b).zip(c).zip(u) {
                let (i, j, k) = (*x, *y, *z);
                *x = m[0]*i + m[1]*j + m[2]*k + w[0]*v;
                *y = m[3]*i + m[4]*j + m[5]*k + w[1]*v;
                *z = m[6]*i + m[7]*j + m[8]*k + w[2]*v;
            }
        });
    }

    /// The streams of every token in llama.cpp's layout: token, embedding, stream.
    fn streams_ref_layout(&self, xs: &[Vec<f32>]) -> Vec<f32> {
        let n = self.cfg.n_embd;
        xs.iter().flat_map(|x| (0..n).flat_map(move |e| (0..3).map(move |s| x[s * n + e]))).collect()
    }

    /// Open the device copies of the recurrent layers on the first call. Empty (and the CPU path for good) without a
    /// GPU, with `STRATA_NEMO_NOGDP` set, or when a recurrent layer's matrices are not all in VRAM.
    fn open_gdev(&mut self) {
        if !self.gdev.is_empty() || std::env::var_os("STRATA_NEMO_NOGDP").is_some() { return; }
        let Some(d) = crate::deepseek::mat::dev::get() else { return };
        let d = d.lock().unwrap();
        let cuda = d.info().0 == "cuda";
        if cuda {
            if !fast()
                || self.cfg.d_state != 128 || self.cfg.d_value != 64 || HOUSEHOLDER != 3 { return; }
        } else if !matches!(d.info().0, "vulkan" | "hip") { return; }  // the other backends keep the recurrent state on the host
        let cfg = &self.cfg;
        let (h, dv, r) = (cfg.n_group, cfg.d_value, HOUSEHOLDER);
        let ch = h * (cfg.d_state + r * (cfg.d_state + dv));
        let work = cfg.n_embd + 2 * ch + h + r * h + 2 * h * dv + cfg.n_embd;
        let mut out = vec![];
        for (il, l) in self.layers.iter().enumerate() {
            let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &l.mixer else { out.push(None); continue };
            if [q, k, v, o, gate, alpha, beta].iter().any(|m| d.part_of(m) != Some(0) || m.gpu == Some(crate::deepseek::mat::dev::STAGED)) { return; }
            match d.nemo_gdp_new(conv, a, dt_b, norm, self.rec[il].conv.len(), self.rec[il].state.len(), work) {
                Some(g) => out.push(Some(g)),
                None => return,
            }
        }
        self.gdev = out;
        // Vulkan supports sparse decode too. HIP hands sparse selection back to the host.
        if !cuda { self.ndev = self.build_ndev(&d); if std::env::var_os("STRATA_NEMO_DEBUG").is_some() { eprintln!("ndev built: {}", self.ndev.is_some()); } }
    }

    /// The device streams, norms and caches of the all-device decode; None unless every attention layer's matrices and the
    /// output head are in VRAM.
    fn build_ndev(&self, d: &crate::deepseek::mat::dev::Dev) -> Option<super::dev::NemoDev> {
        use super::dev::{self as nd, DevFfn, DevKv, DevLayer};
        if std::env::var_os("STRATA_NEMO_NODEV").is_some() { return None; }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let ok = |m: &Mat| m.gpu.is_some() && m.gpu != Some(crate::deepseek::mat::dev::STAGED);
        if !ok(&self.out_w) { if std::env::var_os("STRATA_NEMO_DEBUG").is_some() { eprintln!("ndev: out_w not resident (gpu={:?})", self.out_w.gpu); } return None; }
        let cache_rows = if d.info().0 == "hip" { cfg.n_ctx.min(cfg.idx_top_k).min(2048) } else { cfg.n_ctx };
        let mut layers = vec![];
        for l in &self.layers {
            let kv = match &l.mixer {
                Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, k_norm } => {
                    if ![q, k, v, o, idx_k, idx_q, idx_w].iter().all(|m| ok(m)) { if std::env::var_os("STRATA_NEMO_DEBUG").is_some() { eprintln!("ndev: attn matrices not resident"); } return None; }
                    Some(DevKv { kc: d.parts[0].be.alloc(2 * cache_rows * cfg.head_dim).ok()?, vc: d.parts[0].be.alloc(2 * cache_rows * cfg.head_dim).ok()?, ic: d.parts[0].be.alloc(2 * cache_rows * cfg.idx_dim).ok()?,
                                 nw: nd::upload(d, &k_norm.0)?, nb: nd::upload(d, &k_norm.1)?, qnw: nd::upload(d, &q_norm.0)?, qnb: nd::upload(d, &q_norm.1)? })
                }
                Mixer::Gdp { .. } => None,
            };
            let ffn = match &l.ffn {
                Some((norm, h, f)) => {
                    let route = match f { Ffn::Moe { read_route, pre_norm, .. } => Some((nd::upload(d, read_route)?, nd::upload(d, pre_norm)?)), _ => None };
                    Some(DevFfn { norm: nd::upload(d, norm)?, hc: nd::hc_buf(d, &h.read, &h.write, &h.mix)?, route })
                }
                None => None,
            };
            layers.push(DevLayer { attn_norm: nd::upload(d, &l.attn_norm)?, attn_hc: nd::hc_buf(d, &l.hc_attn.read, &l.hc_attn.write, &l.hc_attn.mix)?, ffn, kv });
        }
        Some(nd::NemoDev {
            cache_rows,
            route_buf: nd::RouteBuffer::new(d, cfg.n_expert + cfg.latent),
            n, xs: nd::zeros(d, 3 * n)?, cur: nd::zeros(d, n)?, fin: nd::zeros(d, 2 * n)?, upd: nd::zeros(d, n)?,
            q: nd::zeros(d, cfg.n_head * cfg.head_dim)?, k: nd::zeros(d, cfg.head_dim)?, v: nd::zeros(d, cfg.head_dim)?, ik: nd::zeros(d, cfg.idx_dim)?,
            att: nd::zeros(d, cfg.n_head * cfg.head_dim)?, logits: nd::zeros(d, cfg.n_vocab)?,
            head_read: nd::upload(d, &self.head_read)?, out_norm: nd::upload(d, &self.out_norm)?,
            ctx: cfg.n_ctx, idx_norm: nd::zeros(d, n)?, idx_q_out: nd::zeros(d, cfg.idx_heads * cfg.idx_dim)?,
            idx_w_out: nd::zeros(d, cfg.idx_heads)?, sel_scores: nd::zeros(d, (cfg.n_ctx + 65538).max(cfg.n_head * 32 * 260))?, sel_ids: nd::zeros(d, cfg.idx_top_k)?,
            layers,
        })
    }

    fn attn_dims(&self) -> super::dev::AttnDims {
        super::dev::AttnDims { nh: self.cfg.n_head, hd: self.cfg.head_dim, id: self.cfg.idx_dim, ih: self.cfg.idx_heads, top_k: self.cfg.idx_top_k }
    }

    fn restore_prefix(&self, il: usize, kv: &mut Kv) {
        if kv.device_prefix == 0 { return; }
        debug_assert_eq!(kv.device_prefix, kv.packed_rows);
        debug_assert_eq!(kv.k.len(), 0);
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let [k, v, idx] = self.ndev.as_ref().unwrap().packed_prefix(&d, il, kv.device_prefix, self.attn_dims())
            .expect("prompt K/V readback");
        (kv.k, kv.v, kv.idx) = (KvStore::F16(k), KvStore::F16(v), KvStore::F16(idx));
        kv.device_prefix = 0;
    }

    fn restore_prefixes(&mut self) {
        for il in 0..self.kv.len() {
            if self.kv[il].device_prefix == 0 { continue; }
            let mut kv = std::mem::take(&mut self.kv[il]);
            self.restore_prefix(il, &mut kv);
            self.kv[il] = kv;
        }
    }

    /// The host `kv` is current (rows `0..dev_rows` come back from the device).
    fn kv_to_host(&mut self) {
        if !self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let (k, v, idx) = nd.kv_down(&d, il, self.dev_rows, self.attn_dims()).expect("nemochonk: read back a K/V cache");
            let mut store = Kv::new(self.kv8);
            for row in k.chunks_exact(self.cfg.head_dim) { store.k.push_row(row, self.kv8); }
            for row in v.chunks_exact(self.cfg.head_dim) { store.v.push_row(row, self.kv8); }
            for row in idx.chunks_exact(self.cfg.idx_dim) { store.idx.push_row(row, self.kv8); }
            self.kv[il] = store;
        }
        self.kv_dev = false;
    }

    /// The device caches are current: `rows` rows of the host `kv` go up.
    fn kv_to_device(&mut self, rows: usize) {
        if self.kv_dev { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let nd = self.ndev.as_ref().unwrap();
        for il in 0..self.layers.len() {
            if nd.layers[il].kv.is_none() { continue; }
            let kv = &self.kv[il];
            assert_eq!(kv.device_prefix + kv.k.rows(self.cfg.head_dim), rows, "nemochonk: host K cache rows");
            if kv.packed_rows == rows { continue; }
            // The host cache already contains the exact binary16 device rows.
            if let (KvStore::F16(k), KvStore::F16(v), KvStore::F16(i)) = (&kv.k, &kv.v, &kv.idx) {
                let start = kv.packed_rows - kv.device_prefix;
                nd.append_half(&d, il, &k[start*self.cfg.head_dim..], &v[start*self.cfg.head_dim..],
                    &i[start*self.cfg.idx_dim..], kv.packed_rows, self.attn_dims()).expect("nemochonk: upload packed cache");
                continue;
            }
            let kf = kv.k.materialize(self.cfg.head_dim, self.kv8);
            let vf = kv.v.materialize(self.cfg.head_dim, self.kv8);
            let icf = kv.idx.materialize(self.cfg.idx_dim, self.kv8);
            nd.kv_up(&d, il, &kf, &vf, &icf, kv.packed_rows, self.attn_dims()).expect("nemochonk: upload a K/V cache");
        }
        self.kv_dev = true;
        self.dev_rows = rows;
    }

    /// Make the host `rec` current (a CPU forward follows a run of GPU tokens).
    fn rec_to_host(&mut self) {
        if !self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            let (c, s) = d.nemo_gdp_get(g, self.rec[il].conv.len(), self.rec[il].state.len()).expect("nemochonk: read back a recurrent state");
            self.rec[il].conv = c;
            self.rec[il].state = s;
        }
        self.on_device = false;
    }

    /// Make the device copies current (GPU tokens follow a CPU forward).
    fn rec_to_device(&mut self) {
        if self.on_device { return; }
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for (il, g) in self.gdev.iter().enumerate() {
            let Some(g) = g else { continue };
            d.nemo_gdp_set(g, &self.rec[il].conv, &self.rec[il].state).expect("nemochonk: upload a recurrent state");
        }
        self.on_device = true;
    }

    /// `gdp_gpu` next to the CPU `gdp` on a copy of the same state: prints the relative error of the layer's output and of
    /// the state it leaves. Returns the GPU's output.
    fn gdp_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec).pop().unwrap();
        let got = self.gdp_gpu(il, &curs[0]);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp layer {il}: out {:.2e} state {:.2e} conv {:.2e}", rel(&got, &want), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        vec![got]
    }

    /// One token through recurrent layer `il` on the GPU, one round trip.
    fn gdp_gpu(&self, il: usize, cur: &[f32]) -> Vec<f32> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        d.nemo_gdp_step(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, cur, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, 1e-6, cfg.decay_min)
            .expect("nemochonk: recurrent layer on the GPU")
    }

    /// A chunk of tokens through recurrent layer `il` on the GPU, one round trip (state and conv state stay on the device).
    fn gdp_chunk_gpu(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        let x = curs.concat();
        let t0 = std::time::Instant::now();
        let y = d.nemo_gdp_chunk(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, &x, curs.len(), cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, cfg.decay_min, None)
            .expect("nemochonk: recurrent layer chunk on the GPU");
        CORE_NS.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// `gdp_chunk_gpu` next to the CPU `gdp` on a copy of the same state (`STRATA_NEMO_CHECK_GDP`): prints the relative errors.
    fn gdp_chunk_checked(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cl, sl) = (self.rec[il].conv.len(), self.rec[il].state.len());
        let g = self.gdev[il].as_ref().unwrap();
        let (c0, s0) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let mut rec = Rec { conv: c0, state: s0 };
        let want = self.gdp(il, curs, &mut rec);
        let got = self.gdp_chunk_gpu(il, curs);
        let (c1, s1) = crate::deepseek::mat::dev::get().unwrap().lock().unwrap().nemo_gdp_get(g, cl, sl).unwrap();
        let rel = |a: &[f32], b: &[f32]| { let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2))); (n / d.max(1e-30)).sqrt() };
        eprintln!("CHECK gdp chunk of {} layer {il}: out {:.2e} state {:.2e} conv {:.2e}", curs.len(), rel(&got.concat(), &want.concat()), rel(&s1, &rec.state), rel(&c1, &rec.conv));
        got
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> { self.forward(&[tok], true) }

    /// Run `toks` through the model; logits only for the last one. All but the last go in chunks of
    /// `STRATA_NEMO_CHUNK` tokens (default 1024; a tensor dump takes the prompt whole).
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let chunk: usize = std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(if self.dumping() { usize::MAX } else { 1024 });
        // A long prefill can displace cold mapped experts. Fault them back in
        // while the GPU processes the last chunks.
        if toks.len() >= 65536 && std::env::var_os("STRATA_NEMO_REWARM").is_some() {
            // Faster Radeon prompt chunks leave too little I/O time in the final 16k.
            let gpu_prompt = std::env::var("STRATA_NEMO_PROMPT_GPU").as_deref() == Ok("1");
            let lead = if gpu_prompt { 49152 } else { 16384 };
            let mut toks = toks;
            if chunk == 1024 && self.toks.is_empty() && gpu_prompt
                && std::env::var("STRATA_NEMO_BALANCE").as_deref() == Ok("1") {
                for n in balanced_prefix(toks.len()) {
                    let (part, rest) = toks.split_at(n);
                    self.prompt_part(part, false);
                    crate::term::prefilled(n);
                    toks = rest;
                }
            }
            let split = (toks.len() - lead) / chunk.max(1) * chunk.max(1);
            for part in toks[..split].chunks(chunk.max(1)) {
                self.prompt_part(part, false);
                crate::term::prefilled(part.len());
            }
            // Preserve chunk boundaries without faulting GPU-only pages back in.
            if self.split.is_some() { return self.prefill_chunks(&toks[split..], chunk); }
            // Admission during decode can evict a previously resident pair.
            // Include its file backing as well, so those misses do not hit disk.
            let weights = self.host_experts(true);
            return std::thread::scope(|scope| {
                scope.spawn(move || Self::touch_experts(weights));
                self.prefill_chunks(&toks[split..], chunk)
            });
        }
        self.prefill_chunks(toks, chunk)
    }

    fn prefill_chunks(&mut self, toks: &[u32], chunk: usize) -> Vec<f32> {
        let mut done = 0;
        while done < toks.len() {
            let n = (toks.len() - done).min(chunk.max(1));
            let last = done + n == toks.len();
            let out = self.prompt_part(&toks[done..done + n], last);
            done += n;
            if last { return out; }
            crate::term::prefilled(n);
        }
        vec![]
    }

    // The regular progress line averages from the start of the request.
    // Time each prompt chunk separately, including the final logits.
    fn prompt_part(&mut self, toks: &[u32], last: bool) -> Vec<f32> {
        if std::env::var_os("STRATA_NEMO_CHUNK_TIMINGS").is_none() {
            return self.forward(toks, last);
        }
        let start = self.toks.len();
        let now = std::time::Instant::now();
        let result = self.forward(toks, last);
        let elapsed = now.elapsed();
        eprintln!("NEMO_PREFILL start={start} tokens={} ns={}", toks.len(), elapsed.as_nanos());
        result
    }

    /// `STRATA_NEMO_CHECK_DEV=1`: each all-device decode token is also run on the host path from the same state, and
    /// the logits are compared.
    fn forward(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let p0 = self.toks.len();
        if std::env::var_os("STRATA_NEMO_CHECK_DEV").is_some() && toks.len() == 1 && want && !self.dumping() && !self.force_host {
            self.open_gdev();
            if self.ndev.as_ref().is_some_and(|nd| p0 < nd.cache_rows) {
                self.rec_to_host();
                self.kv_to_host();
                self.restore_prefixes();
                let (rec, kv) = (self.rec.clone(), self.kv.clone());
                self.force_host = true;
                self.chk.clear();
                self.chk_mid.clear();
                let (want_l, _) = self.forward_inner(toks, want, false);
                self.force_host = false;
                self.rec = rec;
                self.kv = kv;
                self.toks.truncate(p0);
                self.on_device = false;
                self.kv_dev = false;
                let (got, _) = self.forward_inner(toks, want, false);
                let (num, den) = got.iter().zip(&want_l).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|x| x.0).unwrap();
                eprintln!("CHECK dev token {p0}: logits rel err {:.2e}, argmax {} vs {}", (num / den.max(1e-30)).sqrt(), top(&got), top(&want_l));
                return got;
            }
        }
        self.forward_inner(toks, want, false).0
    }

    /// Forward with per-position logits (`want_all`: flat `ntoks x vocab`) and the last position's hidden state.
    pub fn forward_all(&mut self, toks: &[u32], want_all: bool) -> (Vec<f32>, Vec<Vec<f32>>) {
        self.forward_inner(toks, true, want_all)
    }

    /// `prefill` plus the hidden state of the last position (for MTP drafting).
    pub fn prefill_all(&mut self, toks: &[u32]) -> (Vec<f32>, Option<Vec<f32>>) {
        let chunk: usize = std::env::var("STRATA_NEMO_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(if self.dumping() { usize::MAX } else { 1024 });
        let mut done = 0;
        let (mut logits, mut hidden) = (vec![], None);
        while done < toks.len() {
            let n = (toks.len() - done).min(chunk.max(1));
            let last = done + n == toks.len();
            if last {
                let (lg, hs) = self.forward_all(&toks[done..done + n], false);
                logits = lg;
                hidden = hs.last().cloned();
            } else {
                let _ = self.forward(&toks[done..done + n], false);
                crate::term::prefilled(n);
            }
            done += n;
        }
        (logits, hidden)
    }

    fn forward_inner(&mut self, toks: &[u32], want: bool, want_all: bool) -> (Vec<f32>, Vec<Vec<f32>>) {
        let t0 = std::time::Instant::now();
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let p0 = self.toks.len();
        self.toks.extend_from_slice(toks);
        let dump = self.dumping();
        // One token with no dump: the recurrent layers run on the GPU. Anything else reads the host state.
        if nt == 1 && !dump && !self.force_host { self.open_gdev(); }
        let gpu_gdp = nt == 1 && !dump && !self.force_host && !self.gdev.is_empty();
        // A prompt chunk: the recurrent layers run on the GPU too, their state staying there.
        if nt > 1 && !dump && !self.force_host && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none() { self.open_gdev(); }
        let gpu_chunk = nt > 1 && !dump && !self.force_host && !self.gdev.is_empty() && std::env::var_os("STRATA_NEMO_NOGDPCHUNK").is_none();
        if gpu_gdp && self.ndev.as_ref().is_some_and(|nd| p0 < nd.cache_rows) && !(want_all && self.has_mtp()) {
            self.rec_to_device();
            self.kv_to_device(p0);
            let l = self.forward_dev(toks[0], want, p0, t0);
            return (l, vec![]);
        }
        // A follow-up prompt can append to the existing binary16 rows.
        // Leave the prefix on device and materialize it only for CPU fallback.
        if self.kv_dev && self.dev_rows == p0 && p0 >= 2048 && gpu_chunk && !self.kv8
            && self.ndev.as_ref().is_some_and(|nd| p0 + nt <= nd.cache_rows)
            && self.draft.is_none() && std::env::var_os("STRATA_NEMO_HOST_HALF").is_some()
            && std::env::var("STRATA_NEMO_TURNS").as_deref() == Ok("1") {
            for (il, layer) in self.ndev.as_ref().unwrap().layers.iter().enumerate() {
                if layer.kv.is_some() {
                    self.kv[il] = Kv { device_prefix: p0, packed_rows: p0, ..Kv::new(false) };
                }
            }
            self.kv_dev = false;
        }
        self.kv_to_host();
        if gpu_gdp || gpu_chunk { self.rec_to_device(); } else { self.rec_to_host(); }
        // The embedding goes into all three streams.
        if std::env::var_os("STRATA_VISION_DEBUG").is_some() {
            let hits: Vec<usize> = toks.iter().enumerate().filter_map(|(i, _)| self.image_embeds.contains_key(&(p0 + i)).then_some(p0 + i)).collect();
            if !hits.is_empty() { eprintln!("vision overrides: {} hits, first pos {}, first4 {:?}", hits.len(), hits[0], &self.image_embeds[&hits[0]][..4]); }
        }
        let mut xs: Vec<Vec<f32>> = toks.iter().enumerate().map(|(i, &t)| {
            let emb = match self.image_embeds.get(&(p0 + i)) {
                Some(e) => e.clone(),
                None => { let mut e = vec![0f32; n]; self.tok_embd.row_into(t as usize, &mut e); e }
            };
            emb.repeat(3)
        }).collect();
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        let mut streams: Option<super::dev::Prompt> = None;
        let (prompt_start, prompt_end) = if gpu_chunk && fast() && self.device_moe && self.ndev.is_some()
            && nt >= gpu_moe_min().max(5) && nt <= 1024 && n == 3072
            && std::env::var("STRATA_NEMO_PROMPT_GPU").as_deref() == Ok("1")
            && ["STRATA_NEMO_CHECK", "STRATA_NEMO_CHECK_GDP", "STRATA_NEMO_NOFUSE"].iter().all(|k| std::env::var_os(k).is_none()) {
            // Start only after the last layer that would require staged weights
            // or different buffer dimensions. GDP state cannot be replayed on failure.
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            // Keep the leading and trailing dense layers on their original
            // path, including the host tanhf rounding in squared ReLU.
            let end = self.layers.iter().rposition(|l| matches!(&l.ffn, Some((_, _, Ffn::Moe { .. })))).map_or(0, |i| i+1);
            let start = self.layers[..end].iter().rposition(|l| {
                let resident = |m: &Mat| d.part_of(m) == Some(0) && m.gpu != Some(crate::deepseek::mat::dev::STAGED);
                let Some((_, _, ffn)) = &l.ffn else { return false };
                let Ffn::Moe { gate_inp, lat_down, lat_up, up_sh, down_sh, .. } = ffn else { return true };
                lat_down.rows > n || lat_up.rows != n || lat_up.cols != lat_down.rows
                    || down_sh.rows != n || gate_inp.cols != n
                    || [gate_inp, lat_down, lat_up, up_sh, down_sh].into_iter().any(|m| !resident(m))
            }).map_or(0, |i| i+1);
            (start, end)
        } else { (0, 0) };
        let lock = || crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
        for il in 0..self.cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            if il == prompt_end && let Some(p) = streams.take() {
                p.download(&lock(), &mut xs, true).expect("prompt dense boundary");
            }
            if il == prompt_start && il < prompt_end {
                streams = super::dev::Prompt::new(&lock(), n, &xs);
                if std::env::var_os("STRATA_DS_PROF").is_some() { eprintln!("prompt streams {}", streams.is_some()); }
            }
            if let Some(p) = &mut streams {
                let nd = self.ndev.as_ref().unwrap();
                let cfg = &self.cfg;
                p.inputs(&lock(), nd, il, cfg.eps).expect("prompt stream inputs");
                match &l.mixer {
                    Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } => {
                        lock().nemo_gdp_chunk(self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o,
                            &[], nt, cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER, cfg.eps, cfg.decay_min,
                            Some(p.mixer_io())).expect("prompt recurrent layer");
                    }
                    Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, k_norm } => {
                        let n_kv = p0+nt;
                        let projected = if !self.kv8 && (cfg.n_head, cfg.head_dim, cfg.idx_heads, cfg.idx_dim, cfg.idx_top_k) == (16,256,4,128,2048)
                            && n_kv <= 262144 && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
                            && std::env::var_os("STRATA_NEMO_HOST_ATT_IO").is_none() {
                            p.attention_project(&lock(), [q,k,v,idx_k,idx_w], o, n_kv)
                        } else { None };
                        if let Some(rows) = projected {
                            let (kp, rest) = rows.split_at(nt*256);
                            let (vp, ik) = rest.split_at(nt*256);
                            let kv = &mut self.kv[il];
                            Self::append_kv(kv, kp, vp, ik, k_norm, cfg, false, nt);
                            let (kf, vf, iq) = if n_kv <= 2048 {
                                (kv.k.materialize(256, false), kv.v.materialize(256, false), None)
                            } else {
                                let curs = p.index_input(&lock()).expect("prompt index input");
                                let mut normed = vec![0.; curs.len()];
                                normed.par_chunks_mut(n).zip(curs.par_chunks(n)).for_each(|(y,x)| {
                                    layer_norm(x, &q_norm.0, &q_norm.1, cfg.norm_eps, y);
                                });
                                let projected = p.index_project(&lock(), idx_q, &normed).is_some();
                                let iq = (!projected).then(|| matvec_rows(idx_q, &normed.chunks_exact(n).collect::<Vec<_>>()));
                                let dims = self.attn_dims();
                                let kv = &mut self.kv[il];
                                let d = lock();
                                match (&kv.k, &kv.v, &kv.idx) {
                                    (KvStore::F16(k), KvStore::F16(v), KvStore::F16(i)) =>
                                        if kv.device_prefix != 0 {
                                            assert_eq!(kv.device_prefix, p0);
                                            nd.append_half(&d, il, k, v, i, p0, dims)
                                        } else {
                                            nd.kv_up_half(&d, il, k, v, i, kv.packed_rows, dims)
                                        },
                                    (KvStore::F32(k), KvStore::F32(v), KvStore::F32(i)) =>
                                        nd.kv_up(&d, il, k, v, i, kv.packed_rows, dims),
                                    _ => unreachable!(),
                                }.expect("prompt KV upload");
                                kv.packed_rows = n_kv;
                                // All prefix rows have just been uploaded as binary16.
                                // Leave system RAM for the mapped expert weights.
                                if matches!(kv.k, KvStore::F16(_)) && self.draft.is_none() {
                                    kv.device_prefix = n_kv;
                                    for store in [&mut kv.k, &mut kv.v, &mut kv.idx] {
                                        if let KvStore::F16(buf) = store { buf.clear(); }
                                    }
                                }
                                (vec![], vec![], iq)
                            };
                            p.attention_finish(&lock(), nd.layers[il].kv.as_ref().unwrap(), o, p0, &kf, &vf, iq.as_deref())
                                .expect("prompt attention projection");
                        } else {
                            let curs = p.attention_input(&lock()).expect("prompt attention input");
                            let mut kv = std::mem::take(&mut self.kv[il]);
                            let upd = self.attention(il, &curs, p0, &mut kv);
                            self.kv[il] = kv;
                            p.attention_output(&lock(), &upd).expect("prompt attention output");
                        }
                    }
                }
                t_mix += t1.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                p.after_mixer(&lock(), nd, il, cfg.eps).expect("prompt mixer residual");
                match &l.ffn {
                    Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, .. })) => {
                        let pair = p.project(&lock(), [gate_inp, lat_down, up_sh, down_sh], RELU_CLAMP)
                            .expect("prompt router and shared expert");
                        self.moe(il, &[], &[], Some(pair), Some(p));
                    }
                    Some((_, _, Ffn::Dense { .. })) => unreachable!(),
                    None => {}
                }
                t_ffn += t1.elapsed().as_secs_f64();
                continue;
            }
            let curs = self.read(&xs, &l.hc_attn.read, &l.attn_norm);
            // The router reads the streams as they are before the mixer, with its own weights.
            let routed = match &l.ffn { Some((_, _, Ffn::Moe { read_route, pre_norm, .. })) => Some(self.read(&xs, read_route, pre_norm)), _ => None };
            if dump { self.tr("attn_norm", il as i32, &curs.concat()); }
            let upd = match &l.mixer {
                Mixer::Gdp { .. } if gpu_gdp && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_gdp => vec![self.gdp_gpu(il, &curs[0])],
                Mixer::Gdp { .. } if gpu_chunk && std::env::var_os("STRATA_NEMO_CHECK_GDP").is_some() => self.gdp_chunk_checked(il, &curs),
                Mixer::Gdp { .. } if gpu_chunk => self.gdp_chunk_gpu(il, &curs),
                Mixer::Gdp { .. } => {
                    let mut rec = std::mem::take(&mut self.rec[il]);
                    let upd = self.gdp(il, &curs, &mut rec);
                    self.rec[il] = rec;
                    upd
                }
                Mixer::Attn { .. } => {
                    let mut kv = std::mem::take(&mut self.kv[il]);
                    let upd = self.attention(il, &curs, p0, &mut kv);
                    self.kv[il] = kv;
                    upd
                }
            };
            if dump { self.tr("dbg_mixer_out", il as i32, &upd.concat()); }
            self.write(&mut xs, &l.hc_attn, &upd);
            if dump { self.tr("dbg_streams_mid", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk_mid.push(xs[0].clone()); }
            t_mix += t1.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            if let Some((norm, h, ffn)) = &l.ffn {
                let curs = self.read(&xs, &h.read, norm);
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, routed.as_ref().unwrap(), None, None),
                };
                if dump { self.tr("dbg_ffn_out", il as i32, &upd.concat()); }
                self.write(&mut xs, h, &upd);
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if dump { self.tr("l_out", il as i32, &self.streams_ref_layout(&xs)); }
            if self.force_host { self.chk.push(xs[0].clone()); }
        }
        if let Some(p) = streams {
            if want { p.download(&lock(), &mut xs, want_all).expect("prompt stream readback"); }
            else { lock().parts[0].be.sync().expect("prompt completion"); }
        }
        let mut logits = vec![];
        let mut hiddens: Vec<Vec<f32>> = vec![];
        if want {
            let rows_src: &[Vec<f32>] = if want_all { &xs } else { &xs[nt - 1..] };
            let cur = self.read(rows_src, &self.head_read, &self.out_norm);
            self.tr("result_norm", -1, &cur[cur.len() - 1]);
            logits = matvec_rows(&self.out_w, &rows_of(&cur));
            hiddens = cur;
        }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            eprintln!("  gdp proj {:.0} tail {:.0} wo {:.0} ms", PROJ_NS.swap(0, Relaxed) as f64 / 1e6, TAIL_NS.swap(0, Relaxed) as f64 / 1e6, WO_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, cpu experts {:.0} ms, join {:.0} ms", R2_NS.swap(0, Relaxed) as f64 / 1e6, M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, JOIN_NS.swap(0, Relaxed) as f64 / 1e6);
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  recurrent cores {:.1} ms, attention {:.1} ms, experts in VRAM {} of {}, admitted {}", CORE_NS.swap(0, Relaxed) as f64 / 1e6, ATT_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        if want { self.last_hidden = hiddens.last().cloned(); }
        (logits, hiddens)
    }

    /// One token with the streams on the GPU (`dev.rs`): the mixers queue without a readback; each layer's FFN runs on the host
    /// from one readback of its block input and router input.
    fn forward_dev(&mut self, tok: u32, want: bool, p0: usize, t0: std::time::Instant) -> Vec<f32> {
        use crate::deepseek::mat::dev;
        let cfg = &self.cfg;
        let (h, dk, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let mut emb = vec![0f32; cfg.n_embd];
        if let Some(row) = self.image_embeds.get(&p0) {
            emb.copy_from_slice(row);
        } else {
            self.tok_embd.row_into(tok as usize, &mut emb);
        }
        let nd = self.ndev.as_ref().unwrap();
        let lock = || dev::get().unwrap().lock().unwrap();
        nd.embed(&lock(), &emb).expect("nemochonk: embed");
        // Launcher options stay constant for the entire token.
        let device_io = fast() && std::env::var_os("STRATA_NEMO_LEGACY_IO").is_none();
        let fused = device_io && self.device_moe && gpu_moe_min() > 1
            && std::env::var_os("STRATA_NEMO_NOFUSE").is_none();
        let overlap = fused && std::env::var_os("STRATA_NEMO_NOOVERLAP").is_none();
        let (mut t_mix, mut t_ffn) = (0f64, 0f64);
        for il in 0..cfg.n_layer {
            let t1 = std::time::Instant::now();
            let l = &self.layers[il];
            // The device lock is held for the queued ops and the readback only: the host FFN takes it for its own GPU work.
            let mut projected = None;
            let fin = {
                let d = lock();
                let mut route = None;
                if let Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, lat_up, .. })) = &l.ffn {
                    nd.route_read(&d, il, cfg.eps).expect("nemochonk: router input");
                    if overlap {
                        route = nd.early_route(&d, [gate_inp, lat_down, up_sh, down_sh, lat_up]);
                    }
                }
                match &l.mixer {
                    Mixer::Gdp { q, k, v, o, gate, alpha, beta, .. } =>
                        nd.mix_gdp(&d, il, self.gdev[il].as_ref().unwrap(), [q, k, v, alpha, beta, gate], o, (h, dk, dv, r), cfg.eps, cfg.decay_min),
                    Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, .. } =>
                        nd.mix_attn(&d, il, [q, k, v, o, idx_k, idx_q, idx_w], cfg.norm_eps, self.attn_dims(), p0, cfg.eps),
                }.expect("nemochonk: mixer on the GPU");
                t_mix += t1.elapsed().as_secs_f64();
                if fused && let Some((_, _, Ffn::Moe { gate_inp, lat_down, up_sh, down_sh, lat_up, .. })) = &l.ffn {
                    if let Some(route) = route {
                        nd.shared_async(&d, il, cfg.eps, up_sh, down_sh, RELU_CLAMP).expect("nemochonk: shared expert");
                        projected = Some(nd.finish_route(route));
                    } else {
                        projected = nd.moe_read(&d, il, cfg.eps, [gate_inp, lat_down, up_sh, down_sh, lat_up], RELU_CLAMP);
                    }
                }
                let dense_done = device_io && self.chk_mid.is_empty()
                    && matches!(&l.ffn, Some((_, _, Ffn::Dense { up, down }))
                        if nd.dense(&d, il, cfg.eps, up, down, relu_sqr).is_some());
                l.ffn.as_ref().filter(|_| !dense_done && projected.is_none()).map(|_| nd.ffn_in(&d, il, cfg.eps).expect("nemochonk: FFN input"))
            };
            if let Some(want) = self.chk_mid.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} mixer: streams rel err {:.2e}", (num / den.max(1e-30)).sqrt());
            }
            let t1 = std::time::Instant::now();
            if let Some(pair) = projected {
                self.moe(il, &[], &[], Some(pair), None);
            } else if let (Some((_, _, ffn)), Some((curs, routed))) = (&l.ffn, fin) {
                let curs = vec![curs];
                let upd = match ffn {
                    Ffn::Dense { up, down } => self.dense(up, down, &curs),
                    Ffn::Moe { .. } => self.moe(il, &curs, &[routed.unwrap()], None, None),
                };
                nd.ffn_out(&lock(), il, &upd[0]).expect("nemochonk: FFN output");
            }
            t_ffn += t1.elapsed().as_secs_f64();
            if let Some(want) = self.chk.get(il) {
                let got = nd.streams(&lock()).unwrap();
                let (num, den) = got.iter().zip(want).fold((0f64, 0f64), |(n, d), (a, b)| (n + ((a - b) as f64).powi(2), d + (*b as f64).powi(2)));
                eprintln!("CHECK dev layer {il} ({}): streams rel err {:.2e}", if matches!(l.mixer, Mixer::Gdp { .. }) { "gdp" } else { "attn" }, (num / den.max(1e-30)).sqrt());
            }
        }
        self.dev_rows = p0 + 1;
        let logits = if want { nd.head(&lock(), &self.out_w, cfg.eps).expect("nemochonk: head") } else { vec![] };
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!("PROF 1 at {p0}: {:.0} ms (mixers {:.0}, ffn {:.0}), {} GPU round trips [device streams]", t0.elapsed().as_secs_f64() * 1e3, t_mix * 1e3, t_ffn * 1e3,
                crate::deepseek::mat::TRIPS.swap(0, Relaxed));
            { let t = &crate::deepseek::mat::RELU2_T; eprintln!("  relu2 call: host setup {:.1} ms, queue {:.1} ms, wait+readback {:.1} ms", t[0].swap(0, Relaxed) as f64 / 1e6, t[1].swap(0, Relaxed) as f64 / 1e6, t[2].swap(0, Relaxed) as f64 / 1e6); }
            eprintln!("  moe: join {:.1} ms (cpu experts {:.1}, gpu side {:.1}), host routing {:.1} ms", JOIN_NS.swap(0, Relaxed) as f64 / 1e6, CPU_NS.swap(0, Relaxed) as f64 / 1e6, GPUS_NS.swap(0, Relaxed) as f64 / 1e6, ROUTE_NS.swap(0, Relaxed) as f64 / 1e6);
            eprintln!("  relu2_chunk {:.0} ms, moe proj {:.0} ms, lat_up {:.0} ms, experts in VRAM {} of {}, admitted {}", R2_NS.swap(0, Relaxed) as f64 / 1e6,
                M_PROJ_NS.swap(0, Relaxed) as f64 / 1e6, M_UP_NS.swap(0, Relaxed) as f64 / 1e6, HITS[0].swap(0, Relaxed), HITS[1].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
        logits
    }

    fn dense(&self, up: &Mat, down: &Mat, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let mut y = matvec_rows(up, &rows_of(curs));
        y.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
        let out = matvec_rows(down, &y.chunks_exact(up.rows).collect::<Vec<_>>());
        out.chunks_exact(down.rows).map(|c| c.to_vec()).collect()
    }

    /// Recurrent layer: conv over time, three Householder updates of a delta-net state per token, gated output.
    fn gdp(&self, il: usize, curs: &[Vec<f32>], rec: &mut Rec) -> Vec<Vec<f32>> {
        let Mixer::Gdp { q, k, v, o, gate, alpha, beta, conv, a, dt_b, norm } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (h, d, dv, r) = (cfg.n_group, cfg.d_state, cfg.d_value, HOUSEHOLDER);
        let channels = h * (d + r * (d + dv));
        let xs = rows_of(curs);
        let nt = curs.len();
        let t_proj = std::time::Instant::now();
        let mut p = proj(&[q, k, v, alpha, beta, gate], &xs).into_iter();
        let (qp, kp, vp, al, be, gt) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        PROJ_NS.fetch_add(t_proj.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let scale = 1.0 / (d as f32).sqrt();
        let t_core = std::time::Instant::now();
        // Conv input: the three rows before this chunk, then the chunk's q, k and v.
        let mut inp = std::mem::take(&mut rec.conv);
        inp.reserve(nt * channels);
        for t in 0..nt {
            inp.extend_from_slice(&qp[t * h * d..(t + 1) * h * d]);
            inp.extend_from_slice(&kp[t * h * d * r..(t + 1) * h * d * r]);
            inp.extend_from_slice(&vp[t * h * dv * r..(t + 1) * h * dv * r]);
        }
        // out[c] = sum_j w[c][j] * input[t - 3 + j], then silu.
        let mut mixed = vec![0f32; nt * channels];
        mixed.par_chunks_mut(channels).enumerate().for_each(|(t, m)| {
            for (c, m) in m.iter_mut().enumerate() {
                let w = &conv[c * 4..c * 4 + 4];
                *m = silu(w[0] * inp[t * channels + c] + w[1] * inp[(t + 1) * channels + c] + w[2] * inp[(t + 2) * channels + c] + w[3] * inp[(t + 3) * channels + c]);
            }
        });
        rec.conv = inp[nt * channels..].to_vec();
        // Per token and head: the normalized q and k of each update, the decay and the update strengths.
        let mut qn = vec![0f32; nt * h * d];
        qn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, hd) = (i / h, i % h);
            x.copy_from_slice(&mixed[t * channels + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let mut kn = vec![0f32; nt * r * h * d];
        kn.par_chunks_mut(d).enumerate().for_each(|(i, x)| {
            let (t, step, hd) = (i / (r * h), i / h % r, i % h);
            x.copy_from_slice(&mixed[t * channels + h * d + step * h * d + hd * d..][..d]);
            l2_norm(x, 1e-6);
        });
        let gs: Vec<f32> = (0..nt * h).map(|i| {
            let g = softplus(al[i] + dt_b[i % h]) * a[i % h];
            cfg.decay_min.map_or(g, |m| g.clamp(m, 0.0)).exp()
        }).collect();
        let bs: Vec<f32> = be.iter().map(|&x| sigmoid(x)).collect();
        // Every row of a head's state evolves on its own, so a task takes one row through all the tokens: the row stays
        // in cache, and a head's 64 rows run on different threads.
        let rows: Vec<Vec<f32>> = rec.state.par_chunks_mut(d).enumerate().map(|(idx, row)| {
            let (hd, j) = (idx / dv, idx % dv);
            let mut res = vec![0f32; nt];
            for t in 0..nt {
                // The decay is applied on the first update only.
                let e = gs[t * h + hd];
                for x in row.iter_mut() { *x *= e; }
                for step in 0..r {
                    let kh = &kn[((t * r + step) * h + hd) * d..][..d];
                    let vv = mixed[t * channels + h * d * (1 + r) + step * h * dv + hd * dv + j];
                    let delta = (vv - dot(row, kh)) * bs[(t * r + step) * h + hd];
                    for (x, kk) in row.iter_mut().zip(kh) { *x += delta * kk; }
                }
                // The state is read after the last update.
                res[t] = dot(row, &qn[(t * h + hd) * d..][..d]) * scale;
            }
            res
        }).collect();
        let outs: Vec<Vec<f32>> = (0..nt).map(|t| rows.iter().map(|r| r[t]).collect()).collect();
        CORE_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if self.dumping() {
            // llama.cpp's `attn_output` holds the read of every update ([128, heads, 3 * tokens]); only the last update of
            // a token carries the output, and `new_state` pads the value width to 128.
            let mut o3 = vec![0f32; nt * r * h * d];
            for (t, out) in outs.iter().enumerate() {
                for hd in 0..h { o3[(((t * r + r - 1) * h) + hd) * d..][..dv].copy_from_slice(&out[hd * dv..(hd + 1) * dv]); }
            }
            self.tr("attn_output", il as i32, &o3);
            let mut st = vec![0f32; h * d * d];
            for hd in 0..h { st[hd * d * d..][..dv * d].copy_from_slice(&rec.state[hd * dv * d..(hd + 1) * dv * d]); }
            self.tr("new_state", il as i32, &st);
        }
        let t_tail = std::time::Instant::now();
        // Gate, per-head RMS norm over the value width, then the output projection.
        let mut act: Vec<Vec<f32>> = outs;
        for (t, out) in act.iter_mut().enumerate() {
            for (j, x) in out.iter_mut().enumerate() { *x *= silu(gt[t * h * dv + j]); }
            if self.dumping() { self.tr("dbg_gated", il as i32, out); }
            let mut tmp = vec![0f32; dv];
            for (c, ch) in out.chunks_exact_mut(dv).enumerate() {
                let ones = vec![1f32; dv];
                rms_norm_w(ch, &ones, cfg.eps, &mut tmp);
                for (j, x) in ch.iter_mut().enumerate() { *x = tmp[j] * norm[c * dv + j]; }
            }
            if self.dumping() { self.tr("dbg_normed", il as i32, out); }
        }
        TAIL_NS.fetch_add(t_tail.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_wo = std::time::Instant::now();
        let y = matvec_rows(o, &rows_of(&act));
        WO_NS.fetch_add(t_wo.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    fn append_kv(kv: &mut Kv, kp: &[f32], vp: &[f32], ik: &[f32], k_norm: &(Vec<f32>, Vec<f32>), cfg: &NemoConfig, kv8: bool, nt: usize) {
        let (hd, id) = (cfg.head_dim, cfg.idx_dim);
        if nt > 1 && !kv8 && k_norm.0.len() == id
            && let (KvStore::F16(k), KvStore::F16(v), KvStore::F16(idx)) = (&mut kv.k, &mut kv.v, &mut kv.idx) {
            pack_prompt_kv(k, v, idx, &kp[..nt*hd], &vp[..nt*hd], &ik[..nt*id], k_norm, cfg.norm_eps);
            return;
        }
        let mut nk = vec![0f32; id];
        for t in 0..nt {
            layer_norm(&ik[t * id..(t + 1) * id], &k_norm.0, &k_norm.1, cfg.norm_eps, &mut nk);
            let (nk16, k16, v16) = (round_f16(&nk).collect::<Vec<f32>>(), round_f16(&kp[t * hd..(t + 1) * hd]).collect::<Vec<f32>>(), round_f16(&vp[t * hd..(t + 1) * hd]).collect::<Vec<f32>>());
            kv.idx.push_row(&nk16, kv8);
            kv.k.push_row(&k16, kv8);
            kv.v.push_row(&v16, kv8);
        }
    }

    /// Attention layer: one K/V head, no positions, over the keys the indexer picks (all of them while the context is
    /// no longer than `top_k`).
    fn attention(&self, il: usize, curs: &[Vec<f32>], p0: usize, kv: &mut Kv) -> Vec<Vec<f32>> {
        self.restore_prefix(il, kv);
        let Mixer::Attn { q, k, v, o, idx_k, idx_q, idx_w, q_norm, k_norm } = &self.layers[il].mixer else { unreachable!() };
        let cfg = &self.cfg;
        let (nh, hd, nt) = (cfg.n_head, cfg.head_dim, curs.len());
        let (ih, id) = (cfg.idx_heads, cfg.idx_dim);
        let xs = rows_of(curs);
        let mut p = proj(&[q, k, v, idx_k], &xs).into_iter();
        let (qp, kp, vp, ik) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap(), p.next().unwrap());
        Self::append_kv(kv, &kp, &vp, &ik, k_norm, cfg, self.kv8, nt);
        // The indexer is skipped while no query can see more than `top_k` keys.
        let n_kv = p0 + nt;
        let sel_on = n_kv > cfg.idx_top_k;
        let (iq, iw) = if sel_on {
            let normed: Vec<Vec<f32>> = curs.iter().map(|c| { let mut y = vec![0f32; c.len()]; layer_norm(c, &q_norm.0, &q_norm.1, cfg.norm_eps, &mut y); y }).collect();
            (matvec_rows(idx_q, &rows_of(&normed)), matvec_rows(idx_w, &xs))
        } else { (vec![], vec![]) };
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        let scale = 1.0 / (hd as f32).sqrt();
        let (kc, vc, ic) = (&kv.k, &kv.v, &kv.idx);
        let t_core = std::time::Instant::now();
        if sel_on && fast() && !self.force_host && !self.dumping() && !self.kv8
            && (ih, id, cfg.idx_top_k, nh, hd) == (4, 128, 2048, 16, 256)
            && self.ndev.as_ref().map_or(matches!(kc, KvStore::F32(_)), |nd| n_kv <= nd.cache_rows)
            && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            // Release the device lock before projecting the attention output.
            let (kcf, vcf, icf) = match (kc, vc, ic) {
                (KvStore::F32(a), KvStore::F32(b), KvStore::F32(c)) => (a.as_slice(), b.as_slice(), c.as_slice()),
                _ => (&[][..], &[][..], &[][..]),
            };
            let got = if let Some(nd) = &self.ndev {
                let d = d.lock().unwrap();
                let cache = nd.layers[il].kv.as_ref().unwrap();
                let upload = match (kc, vc, ic) {
                    (KvStore::F16(k), KvStore::F16(v), KvStore::F16(i)) =>
                        nd.kv_up_half(&d, il, k, v, i, kv.packed_rows, self.attn_dims()),
                    _ => nd.kv_up(&d, il, kcf, vcf, icf, kv.packed_rows, self.attn_dims()),
                };
                upload.and_then(|()| {
                    kv.packed_rows = n_kv;
                    d.nemo_packed([cache.kc.addr(), cache.vc.addr(), cache.ic.addr()], &qp, &iq, &iw, nt, n_kv)
                })
            } else {
                d.lock().unwrap().nemo_sparse(&mut kv.sparse, kcf, vcf, icf, &qp, &iq, &iw, nt, n_kv)
            };
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let y = matvec_rows(o, &a.chunks_exact(nh * hd).collect::<Vec<_>>());
                return y.chunks_exact(o.rows).map(|c| c.to_vec()).collect();
            }
            kv.sparse = None;
        }
        // The keys each query attends, ascending (None: all that precede it).
        let picks: Vec<Option<Vec<u32>>> = (0..nt).into_par_iter().map(|t| {
            let valid = p0 + t + 1;
            (sel_on && valid > cfg.idx_top_k).then(|| {
                let qs = &iq[t * ih * id..(t + 1) * ih * id];
                let ws = &iw[t * ih..(t + 1) * ih];
                let packed = (ih == 4).then(|| pack_heads::<4>(qs, id));
                let kv8 = self.kv8;
                let fill = |base: usize, out: &mut [(f32, u32)]| {
                    let n = out.len();
                    let offset = |i: usize| (base + i) * id;
                    let emit = |i: usize, row: [f32; 4]| {
                        let s = row.into_iter().zip(ws).map(|(v, &w)| v.max(0.0) * w * wscale).sum();
                        out[i] = (s, (base + i) as u32);
                    };
                    match (&packed, ic) {
                        (Some(q), KvStore::F32(x)) => packed_dots(q, n, |i| &x[offset(i)..offset(i+1)], emit),
                        (Some(q), KvStore::F16(x)) => half_dots(q, x, n, offset, emit),
                        _ => for (i, dst) in out.iter_mut().enumerate() {
                            let p = base + i;
                            let s = (0..ih).map(|h| ic.dot(p, id, kv8, &qs[h * id..(h + 1) * id]).max(0.0) * ws[h] * wscale).sum();
                            *dst = (s, p as u32);
                        }
                    }
                };
                let mut scored = vec![(0., 0); valid];
                if nt >= 4 { fill(0, &mut scored); }
                else { scored.par_chunks_mut(64).enumerate().for_each(|(i, out)| fill(i * 64, out)); }
                scored.select_nth_unstable_by(cfg.idx_top_k - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                scored.truncate(cfg.idx_top_k);
                let mut p: Vec<u32> = scored.into_iter().map(|s| s.1).collect();
                p.sort_unstable();
                p
            })
        }).collect();
        if self.dumping() && sel_on {
            // llama.cpp's `indexer_top_k` layout: a row of `top_k` ids a token; -1 where a token has fewer keys.
            let mut rows = vec![-1i32; nt * cfg.idx_top_k];
            for (t, p) in picks.iter().enumerate() {
                let all: Vec<u32>;
                let p = match p { Some(p) => p, None => { all = (0..(p0 + t + 1) as u32).collect(); &all } };
                for (d, &k) in rows[t * cfg.idx_top_k..].iter_mut().zip(p) { *d = k as i32; }
            }
            self.tr("indexer_top_k", il as i32, &rows.iter().map(|&x| f32::from_bits(x as u32)).collect::<Vec<_>>());
        }
        let mut att = vec![0f32; nt * nh * hd];
        if !sel_on && !self.dumping() && std::env::var_os("STRATA_NEMO_NOGPUATT").is_none()
            && let Some(d) = crate::deepseek::mat::dev::get()
        {
            let (kf, vf) = (kv.k.materialize(hd, self.kv8), kv.v.materialize(hd, self.kv8));
            let got = { let d = d.lock().unwrap(); d.nemo_attn_chunk(&qp, &kf, &vf, p0, nt, nh, hd, scale) };
            if let Some(a) = got {
                ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                let y = matvec_rows(o, &a.chunks_exact(nh * hd).collect::<Vec<_>>());
                return y.chunks_exact(o.rows).map(|c| c.to_vec()).collect();
            }
        }
        att.par_chunks_mut(nh * hd).zip(picks.into_par_iter()).enumerate().for_each(|(t, (out, picked))| {
            let keys = picked.unwrap_or_else(|| (0..(p0 + t + 1) as u32).collect());
            let n = keys.len();
            let query = &qp[t * nh * hd..(t + 1) * nh * hd];
            if nh == 16 && n > 0 && matches!((kc, vc),
                (KvStore::F32(_), KvStore::F32(_)) | (KvStore::F16(_), KvStore::F16(_))) {
                if nt >= 4 {
                    attend_group::<16>(query, out, kc, vc, &keys, scale);
                } else {
                    out.par_chunks_mut(4 * hd).zip(query.par_chunks(4 * hd)).for_each(|(rows, q)| {
                        attend_group::<4>(q, rows, kc, vc, &keys, scale);
                    });
                }
                return;
            }
            if nt >= 4 {
                let mut sc = vec![0f32; nh * n];
                let kv8 = self.kv8;
                for (i, &k) in keys.iter().enumerate() {
                    for h in 0..nh { sc[h * n + i] = kc.dot(k as usize, hd, kv8, &query[h * hd..(h + 1) * hd]) * scale; }
                }
                for p in sc.chunks_exact_mut(n) { normalize_scores(p); }
                for (i, &k) in keys.iter().enumerate() {
                    for h in 0..nh {
                        let w = sc[h * n + i];
                        vc.axpy(k as usize, hd, kv8, w, &mut out[h * hd..(h + 1) * hd]);
                    }
                }
                return;
            }
            let kv8 = self.kv8;
            out.par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
                let qh = &qp[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut p: Vec<f32> = keys.iter().map(|&k| kc.dot(k as usize, hd, kv8, qh) * scale).collect();
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for (s, &k) in p.iter().zip(&keys) {
                    let w = s / z;
                    vc.axpy(k as usize, hd, kv8, w, o);
                }
            });
        });
        ATT_NS.fetch_add(t_core.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let y = matvec_rows(o, &att.chunks_exact(nh * hd).collect::<Vec<_>>());
        y.chunks_exact(o.rows).map(|c| c.to_vec()).collect()
    }

    /// Rotate routed-expert inputs in place (`prism.hadamard` files): each `width`-wide row becomes `H (s x)`.
    fn rot_expert_in(&self, x: &mut [f32], width: usize) {
        if width == 0 { return; }
        if let Some(h) = &self.hadamard { x.par_chunks_mut(width).for_each(|r| h.rotate(r)); }
    }

    #[cfg(target_os = "linux")]
    pub(super) fn take_vision(&mut self) -> Option<crate::vision::VisionProjector> { self.vision.take() }
    pub fn set_vision(&mut self, v: Option<crate::vision::VisionProjector>) { self.vision = v; }
    pub fn vision(&self) -> Option<&crate::vision::VisionProjector> { self.vision.as_ref() }
    pub(super) fn image_prefix_matches(&self, next: &std::collections::BTreeMap<usize, Vec<f32>>, n: usize) -> bool {
        self.image_embeds.range(..n).eq(next.range(..n))
    }

    pub(super) fn has_image_embeds(&self) -> bool { !self.image_embeds.is_empty() }
    pub fn set_image_embeds(&mut self, m: std::collections::BTreeMap<usize, Vec<f32>>) { self.image_embeds = m; }

    /// Routed experts on the GPU with the rotation between up and down (`prism.hadamard` files): the fused
    /// `relu2_chunk` cannot rotate the activations, so the ups and downs are separate grouped GEMMs with the
    /// rotation on the host activations between them. Returns the flat weighted sums, token-major.
    fn experts_split_gpu(&self, g: &[&(usize, &Vec<(usize, usize)>, Mat, Mat)], sels: &[Vec<(usize, f32)>], lat: &[f32], nl: usize) -> Vec<f32> {
        let nt = sels.len();
        if g.is_empty() { return vec![0f32; nt * nl]; }
        let xs: Vec<f32> = g.iter().flat_map(|x| x.1.iter().flat_map(|&(t, _)| lat[t * nl..(t + 1) * nl].iter().copied())).collect();
        let mut y = matvec_rows_many(&g.iter().map(|x| (x.2, x.1.len())).collect::<Vec<_>>(), &xs);
        y.iter_mut().for_each(|v| *v = relu_sqr(*v));
        self.rot_expert_in(&mut y, g[0].2.rows);
        let d = matvec_rows_many(&g.iter().map(|x| (x.3, x.1.len())).collect::<Vec<_>>(), &y);
        let mut out = vec![0f32; nt * nl];
        let mut at = 0usize;
        for x in g {
            for &(t, kk) in x.1 {
                let w = sels[t][kk].1;
                for j in 0..nl { out[t * nl + j] += w * d[at + j]; }
                at += nl;
            }
        }
        out
    }

    /// The routed experts of a prompt chunk on the GPU: every expert in VRAM or streamed up (`staged`), in groups that
    /// bound the temporary VRAM, each group one `relu2_chunk` call; a group the GPU cannot take runs on the CPU.
    /// Returns the weighted sums of the experts' down rows per token, and the shared expert's down rows (`shared`
    /// when the device path already produced them, else computed from `sh_act`).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_chunk(&self, by_e: &[Vec<(usize, usize)>], sels: &[Vec<(usize, f32)>], lat: &[f32],
                         sh_act: &[f32], up_exps: &Mat, down_exps: &Mat, down_sh: &Mat, shared: Option<Vec<f32>>) -> (Vec<Vec<f32>>, Vec<f32>) {
        let cfg = &self.cfg;
        let (ne, nl, nt, k) = (cfg.n_expert, cfg.latent, sels.len(), cfg.n_used);
        let speed = fast() && self.device_moe;
        let cpumin: usize = std::env::var("STRATA_NEMO_CPUMIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if speed { 4 } else { 24 });
        let swap = self.split.as_ref().map(|(_, b)| b.lock().unwrap());
        let mut exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter().enumerate().filter(|(_, uses)| !uses.is_empty()).map(|(e, uses)| {
            // Reserve cache space for hot experts across the model. Otherwise the
            // first few layers can fill it with experts used only once in the prompt.
            if speed && uses.len() <= cpumin {
                let up = up_exps.expert_host(e, ne);
                let down = down_exps.expert_host(e, ne);
                let cached = crate::deepseek::mat::dev::get().is_some_and(|d| {
                    let d = d.lock().unwrap();
                    d.resident(up.data) && d.resident(down.data)
                });
                if !cached { return (e, uses, up.staged(), down.staged()); }
            }
            let (up, down) = (up_exps.expert_opt(e, ne, false), down_exps.expert_opt(e, ne, false));
            // An expert with only one matrix in VRAM streams both: the call needs them on one device.
            let both = up.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED) && down.gpu.is_some_and(|g| g != crate::deepseek::mat::dev::STAGED);
            if both { (e, uses, up, down) } else { (e, uses, up_exps.expert_host(e, ne).staged(), down_exps.expert_host(e, ne).staged()) }
        }).collect();
        if let Some(b) = swap.as_deref() {
            for x in &mut exs {
                x.2 = b.resolve(x.2);
                x.3 = b.resolve(x.3);
            }
        }
        let resident = exs.iter().filter(|x| x.2.gpu != Some(crate::deepseek::mat::dev::STAGED)).count();
        HITS[0].fetch_add(resident as u64, std::sync::atomic::Ordering::Relaxed);
        HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            const NB: usize = 6;
            let edges = [1usize, 5, 9, 17, 33, usize::MAX];
            let mut cnt = [0usize; NB];
            let mut bts = [0usize; NB];
            let mut tot = 0usize;
            for x in &exs {
                if x.2.gpu != Some(crate::deepseek::mat::dev::STAGED) { continue; }
                let n = x.1.len();
                let b = edges.iter().position(|&e| n < e).unwrap_or(NB - 1);
                cnt[b] += 1;
                bts[b] += x.2.data.len() + x.3.data.len();
                tot += x.2.data.len() + x.3.data.len();
            }
            let names = ["1", "2..4", "5..8", "9..16", "17..32", "33+"];
            let line: Vec<String> = (0..NB).map(|i| format!("{}: {} ({:.1}%)", names[i], cnt[i], if tot > 0 { 100.0 * bts[i] as f64 / tot as f64 } else { 0.0 })).collect();
            eprintln!("CHUNK HIST staged experts {} ({} MiB): {}", cnt.iter().sum::<usize>(), tot >> 20, line.join("  "));
        }
        // Staged experts with at most `STRATA_NEMO_CPUMIN` token uses run on the CPU concurrently with the GPU groups.
        let staged = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu == Some(crate::deepseek::mat::dev::STAGED);
        let (cpu_exs, gpu_exs): (Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>, Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)>) =
            exs.iter().partition(|x| cpumin > 0 && staged(x) && x.1.len() <= cpumin);
        let budget = 192usize << 20;
        let sums_gpu = || {
            let mut sums = vec![vec![0f32; nl]; nt];
            let exs = &gpu_exs;
            let mut i = 0;
            while i < exs.len() {
                let (mut j, mut bytes) = (i, 0usize);
                while j < exs.len() && (j == i || bytes + exs[j].2.data.len() + exs[j].3.data.len() <= budget) {
                    if exs[j].2.gpu == Some(crate::deepseek::mat::dev::STAGED) { bytes += exs[j].2.data.len() + exs[j].3.data.len(); }
                    j += 1;
                }
                let g = &exs[i..j];
                let ups: Vec<Mat> = g.iter().map(|x| x.2).collect();
                let downs: Vec<Mat> = g.iter().map(|x| x.3).collect();
                let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, kk)| (t, kk, sels[t][kk].1)).collect()).collect();
                let t_r2 = std::time::Instant::now();
                let got = if self.device_moe {
                    crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, lat, k, RELU_CLAMP, self.hadamard.as_ref().map(|h| (h.signs(down_exps.cols), h.block)))
                } else { None };
                R2_NS.fetch_add(t_r2.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                match got {
                    Some(y) => {
                        if std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                            // The same group on the CPU, to compare the GPU kernel with.
                            let mut want = vec![0f32; nt * nl];
                            for x in g {
                                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                                let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                                let mut h = matvec_rows(&up, &xs);
                                h.iter_mut().for_each(|v| *v = relu_sqr(*v));
                                self.rot_expert_in(&mut h, up.rows);
                                let o = matvec_rows(&down, &h.chunks_exact(up.rows).collect::<Vec<_>>());
                                for (&(t, kk), d) in x.1.iter().zip(o.chunks_exact(nl)) { for (a, b) in want[t * nl..(t + 1) * nl].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                            }
                            let num: f32 = want.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).sum();
                            let den: f32 = want.iter().map(|a| a * a).sum();
                            eprintln!("CHECK group of {} experts: relu2_chunk vs CPU rel err {:.3e}", g.len(), (num / den).sqrt());
                        }
                        for (s, y) in sums.iter_mut().zip(y.chunks_exact(nl)) { for (a, b) in s.iter_mut().zip(y) { *a += b; } }
                    }
                    None => {
                        let outs: Vec<Vec<f32>> = g.par_iter().map(|x| {
                            let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                            let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                            let mut y = matvec_rows(&up, &xs);
                            y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                            self.rot_expert_in(&mut y, up.rows);
                            matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                        }).collect();
                        for (x, dy) in g.iter().zip(&outs) {
                            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) { for (a, b) in sums[t].iter_mut().zip(d) { *a += sels[t][kk].1 * b; } }
                        }
                    }
                }
                i = j;
            }
            sums
        };
        let cpu_outs = || -> Vec<Vec<f32>> {
            let t = std::time::Instant::now();
            let r: Vec<Vec<f32>> = cpu_exs.par_iter().map(|x| {
                let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                let mut y = matvec_rows(&up, &xs);
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                self.rot_expert_in(&mut y, up.rows);
                matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
            }).collect();
            CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            r
        };
        let t_join = std::time::Instant::now();
        // The GPU loop stays on this thread (its staging memcpy is the bottleneck and ran 10% slower on a pool worker);
        // the CPU experts run on the pool from a helper thread.
        let (mut sums, cpu_outs) = if cpu_exs.is_empty() {
            (sums_gpu(), Vec::new())
        } else {
            std::thread::scope(|sc| {
                let h = sc.spawn(cpu_outs);
                let sums = sums_gpu();
                (sums, h.join().expect("nemochonk: CPU experts"))
            })
        };
        JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // The CPU experts' contributions are added after the GPU groups.
        for (x, dy) in cpu_exs.iter().zip(&cpu_outs) {
            for (&(t, kk), d) in x.1.iter().zip(dy.chunks_exact(nl)) {
                let w = sels[t][kk].1;
                for (a, b) in sums[t].iter_mut().zip(d) { *a += w * b; }
            }
        }
        let shared = shared.unwrap_or_else(|| matvec_rows(down_sh, &sh_act.chunks_exact(down_sh.cols).collect::<Vec<_>>()));
        (sums, shared)
    }

    /// Latent MoE: routing on `routed`, experts on its 768-wide projection, the shared expert on `curs`.
    fn moe(&self, il: usize, curs: &[Vec<f32>], routed: &[Vec<f32>], projected: Option<(Vec<f32>, Vec<f32>)>, prompt: Option<&super::dev::Prompt>) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { gate_inp, bias, lat_down, up_exps, down_exps, up_sh, down_sh, .. })) = &self.layers[il].ffn else { unreachable!() };
        let cfg = &self.cfg;
        let device_io = projected.is_some();
        let (ne, nl, nt) = (cfg.n_expert, cfg.latent, if device_io { prompt.map_or(1, |p| p.nt) } else { curs.len() });
        let rs = rows_of(routed);
        // The router, the latent projection and the shared expert's up read inputs that are all ready: one round trip.
        let t_m = std::time::Instant::now();
        let cs = rows_of(curs);
        // One token (decode, no dump): the shared expert's down joins the same round trip, so the grouped expert call below
        // is the only other one. A prompt chunk (no dump) does the same for the whole chunk (`nemo_moe_chunk_in`).
        // `STRATA_NEMO_NOFUSE=1` keeps the separate trips.
        let flat = |v: &[Vec<f32>]| v.concat();
        let fused: Option<(Vec<f32>, Vec<f32>, Vec<f32>)> = if let Some((lg, la)) = projected {
            Some((lg, la, vec![]))
        } else if self.device_moe && !self.dumping() && std::env::var_os("STRATA_NEMO_NOFUSE").is_none() {
            let dev = || crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap());
            if nt == 1 && nt < gpu_moe_min() {
                dev().and_then(|d| d.nemo_moe_in(gate_inp, lat_down, up_sh, down_sh, &routed[0], &curs[0], RELU_CLAMP))
            } else if nt > 1 {
                let (xr, xc) = (flat(routed), flat(curs));
                dev().and_then(|d| d.nemo_moe_chunk_in(gate_inp, lat_down, up_sh, down_sh, &xr, &xc, nt, RELU_CLAMP, None))
            } else { None }
        } else { None };
        let (logits, mut lat, sh_act, pre_shared) = match fused {
            Some((lg, la, sh)) => {
                if nt > 1 && std::env::var_os("STRATA_NEMO_CHECK").is_some() {
                    // The same inputs through the host path, to compare the device chunk with.
                    let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                    let (wl, wla, want_sh) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                    let mut ha = want_sh;
                    ha.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                    let wsh = matvec_rows(down_sh, &ha.chunks_exact(down_sh.cols).collect::<Vec<_>>());
                    let rel = |a: &[f32], b: &[f32]| {
                        let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
                        (n / d.max(1e-30)).sqrt()
                    };
                    eprintln!("CHECK shared expert layer {il}: rel err {:.3e}", rel(&sh, &wsh));
                    eprintln!("CHECK moe proj layer {il}: logits {:.3e} latent {:.3e}", rel(&lg, &wl), rel(&la, &wla));
                }
                (lg, la, Vec::new(), Some(sh))
            }
            None => {
                let mut p = proj_x(&[(gate_inp, &rs), (lat_down, &rs), (up_sh, &cs)]).into_iter();
                let (logits, lat, mut sh_act) = (p.next().unwrap(), p.next().unwrap(), p.nth(0).unwrap());
                sh_act.par_iter_mut().for_each(|v| *v = relu_sqr(*v));
                (logits, lat, sh_act, None)
            }
        };
        M_PROJ_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        self.rot_expert_in(&mut lat, nl);
        if self.dumping() && nt == 1 { self.tr("ffn_moe_logits", il as i32, &logits); }
        // Per token: the experts with the best sigmoid score plus bias, weighted by the plain score.
        let t_route = std::time::Instant::now();
        let sels: Vec<Vec<(usize, f32)>> = logits.par_chunks_exact(ne).map(|lg| {
            let probs: Vec<f32> = lg.iter().map(|&x| sigmoid(x)).collect();
            let idx = top_experts(&probs, bias, cfg.n_used);
            let mut w: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
            if cfg.weights_norm {
                let sum = w.iter().sum::<f32>().max(6.103515625e-5);
                for x in &mut w { *x /= sum; }
            }
            for x in &mut w { *x *= cfg.weights_scale; }
            idx.into_iter().zip(w).collect()
        }).collect();
        if self.dumping() {
            // Expert ids as i32, like llama.cpp's `ffn_moe_topk`.
            let ids: Vec<f32> = sels.iter().flat_map(|s| s.iter().map(|x| f32::from_bits(x.0 as u32))).collect();
            self.tr("ffn_moe_topk", il as i32, &ids);
        }
        let big = nt >= gpu_moe_min() && crate::deepseek::mat::dev_info().is_some();
        let (sums, shared): (Vec<Vec<f32>>, Vec<f32>) = if big {
            // A prompt visits most experts. Direct indexing preserves ascending
            // expert order and token order within a bucket without a tree lookup.
            let mut by_e = vec![Vec::new(); ne];
            for (t, sel) in sels.iter().enumerate() {
                for (k, &(e, _)) in sel.iter().enumerate() { by_e[e].push((t, k)); }
            }
            ROUTE_NS.fetch_add(t_route.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.moe_experts_chunk(&by_e, &sels, &lat, &sh_act, up_exps, down_exps, down_sh, pre_shared)
        } else {
            let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
            for (t, sel) in sels.iter().enumerate() {
                for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
            }
            ROUTE_NS.fetch_add(t_route.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            // Where each expert runs: the ones in VRAM on the GPU (one round trip for the ups, one for the downs), the
            // others on the CPU from the mapped file, both at once. `expert_opt(.., false)` fills free expert-cache room
            // and never evicts.
            let mut exs: Vec<(usize, &Vec<(usize, usize)>, Mat, Mat)> = by_e.iter()
                .map(|(&e, uses)| (e, uses, up_exps.expert_opt(e, ne, false), down_exps.expert_opt(e, ne, false))).collect();
            let resident = |x: &(usize, &Vec<(usize, usize)>, Mat, Mat)| x.2.gpu.is_some() && x.3.gpu.is_some();
            HITS[0].fetch_add(exs.iter().filter(|x| resident(x)).count() as u64, std::sync::atomic::Ordering::Relaxed);
            HITS[1].fetch_add(exs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            // The cache follows what the text routes to: the most used of the experts that missed may take the slots of
            // a less used resident one (`Dev::admit`, one expert a layer at most). `STRATA_NEMO_NOADMIT=1` turns it off.
            let mut swap = self.split.as_ref().map(|(_, b)| b.lock().unwrap());
            if std::env::var_os("STRATA_NEMO_NOADMIT").is_none() && let Some(d) = crate::deepseek::mat::dev::get() {
                let mut d = d.lock().unwrap();
                let mat = |m: Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
                let miss: Vec<usize> = (0..exs.len()).filter(|&i| !resident(&exs[i])).collect();
                let cands: Vec<_> = miss.iter().map(|&i| [mat(exs[i].2), mat(exs[i].3)]).collect();
                if let Some(c) = d.admit_backed(&cands, swap.as_deref_mut()) {
                    let x = &mut exs[miss[c]];
                    for m in [&mut x.2, &mut x.3] { m.gpu = d.ex.get(&(m.data.as_ptr() as usize)).map(|&p| d.exs[p].0); }
                    #[cfg(target_os = "linux")]
                    if let (Some((g, _)), Some(b)) = (&self.split, swap.as_deref_mut()) {
                        b.release(g, x.2.data, x.3.data).expect("release uploaded expert");
                    }
                    ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            let mut exs = exs;
            if let Some(b) = swap.as_deref() {
                for x in &mut exs {
                    x.2 = b.resolve(x.2);
                    x.3 = b.resolve(x.3);
                }
            }
            let gather = |uses: &Vec<(usize, usize)>| -> Vec<f32> { uses.iter().flat_map(|&(t, _)| lat[t * nl..(t + 1) * nl].iter().copied()).collect() };
            if let Some(shared) = pre_shared {
                // The experts in VRAM run as one grouped pair of GEMMs, the others on the CPU at the same time.
                let g: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| resident(x)).collect();
                let c: Vec<&(usize, &Vec<(usize, usize)>, Mat, Mat)> = exs.iter().filter(|x| !resident(x)).collect();
                let cpu_run = |list: &[&(usize, &Vec<(usize, usize)>, Mat, Mat)]| -> Vec<Vec<f32>> {
                    list.par_iter().map(|x| {
                        let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                        let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                        let mut y = matvec_rows(&up, &xs);
                        y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                        self.rot_expert_in(&mut y, up.rows);
                        matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                    }).collect()
                };
                let (ups, downs): (Vec<Mat>, Vec<Mat>) = g.iter().map(|x| (x.2, x.3)).unzip();
                if device_io && fast() && nt == 1 && g.len() + c.len() == cfg.n_used
                    && std::env::var_os("STRATA_NEMO_HOST_COMBINE").is_none()
                    && let Some(h) = &self.hadamard
                    && down_exps.cols == 4096
                    && let Some((_, _, Ffn::Moe { lat_up, routed_norm, .. })) = &self.layers[il].ffn {
                    let slots: Vec<_> = g.iter().chain(&c).map(|x| x.1[0].1).collect();
                    // CPU workers below only access host matrices. The GPU lock
                    // protects the scratch addresses through the final projection.
                    let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
                    if self.ndev.as_ref().unwrap().experts(&d, il, &ups, &downs, &lat, &slots, &sels[0],
                        routed_norm, lat_up, h.signs(4096), h.block, RELU_CLAMP, cfg.eps, || cpu_run(&c)).is_some() {
                        return vec![];
                    }
                }
                let pairs: Vec<Vec<(usize, usize, f32)>> = g.iter().map(|x| x.1.iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                let t_join = std::time::Instant::now();
                let run_gpu = || {
                    let t = std::time::Instant::now();
                    let r = if g.is_empty() { Some(vec![0f32; nt * nl]) } else { crate::deepseek::mat::relu2_chunk(&ups, &downs, &pairs, &lat, cfg.n_used, RELU_CLAMP, self.hadamard.as_ref().map(|h| (h.signs(down_exps.cols), h.block))) };
                    GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    r
                };
                let (gsum, cpu_out) = if c.is_empty() { (run_gpu(), vec![]) } else {
                    rayon::join(run_gpu, || {
                        let t = std::time::Instant::now();
                        let r = cpu_run(&c);
                        CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        r
                    })
                };
                JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                // A grouped call the GPU refused (a scaled matrix, no room): those experts run on the CPU after all.
                let (mut sums, extra): (Vec<Vec<f32>>, Vec<Vec<f32>>) = match gsum {
                    Some(v) => (v.chunks_exact(nl).map(|c| c.to_vec()).collect(), vec![]),
                    None => (vec![vec![0f32; nl]; nt], cpu_run(&g)),
                };
                // The CPU experts of a token are added in its selection order.
                let mut add: Vec<Vec<(usize, &[f32])>> = vec![vec![]; nt];
                let cpu_list: Vec<&&(usize, &Vec<(usize, usize)>, Mat, Mat)> = if extra.is_empty() { c.iter().collect() } else { c.iter().chain(g.iter()).collect() };
                let outs = cpu_out.iter().chain(extra.iter());
                for (x, dy) in cpu_list.iter().zip(outs) {
                    for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { add[t].push((k, d)); }
                }
                for (t, a) in add.iter_mut().enumerate() {
                    a.sort_by_key(|x| x.0);
                    for &(k, d) in a.iter() { let w = sels[t][k].1; for j in 0..nl { sums[t][j] += w * d[j]; } }
                }
                return self.moe_finish(il, sums, shared, nt, device_io, prompt);
            }
            // The shared expert's down rides in the round trip of the routed downs.
            let gpu_side = || -> (Vec<Vec<f32>>, Vec<f32>) {
                let t = std::time::Instant::now();
                let r = (|| {
                let g: Vec<_> = exs.iter().filter(|x| resident(x)).collect();
                let x: Vec<f32> = g.iter().flat_map(|x| gather(x.1)).collect();
                let mut y = if g.is_empty() { vec![] } else { matvec_rows_many(&g.iter().map(|x| (x.2, x.1.len())).collect::<Vec<_>>(), &x) };
                y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                if !g.is_empty() { self.rot_expert_in(&mut y, g[0].2.rows); }
                y.extend_from_slice(&sh_act);
                let mut jobs: Vec<(Mat, usize)> = g.iter().map(|x| (x.3, x.1.len())).collect();
                jobs.push((*down_sh, nt));
                let d = matvec_rows_many(&jobs, &y);
                let mut at = 0;
                let outs = g.iter().map(|x| { at += x.1.len() * nl; d[at - x.1.len() * nl..at].to_vec() }).collect();
                (outs, d[at..].to_vec())
                })();
                GPUS_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let cpu_side = || -> Vec<Vec<f32>> {
                let t = std::time::Instant::now();
                let c: Vec<_> = exs.iter().filter(|x| !resident(x)).collect();
                let r = c.par_iter().map(|x| {
                    let xs: Vec<&[f32]> = x.1.iter().map(|&(t, _)| &lat[t * nl..(t + 1) * nl]).collect();
                    // An expert with only one matrix in VRAM runs wholly on the CPU: its GPU half would cost a round trip.
                    let (up, down) = (Mat { gpu: None, ..x.2 }, Mat { gpu: None, ..x.3 });
                    let mut y = matvec_rows(&up, &xs);
                    y.iter_mut().for_each(|v| *v = relu_sqr(*v));
                    self.rot_expert_in(&mut y, up.rows);
                    matvec_rows(&down, &y.chunks_exact(up.rows).collect::<Vec<_>>())
                }).collect();
                CPU_NS.fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                r
            };
            let t_join = std::time::Instant::now();
            let ((mut a, shared), mut b) = rayon::join(gpu_side, cpu_side);
            JOIN_NS.fetch_add(t_join.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let (mut a, mut b) = (a.drain(..), b.drain(..));
            let res: Vec<Vec<f32>> = exs.iter().map(|x| if resident(x) { a.next().unwrap() } else { b.next().unwrap() }).collect();
            let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
            for (x, dy) in exs.iter().zip(&res) {
                for (&(t, k), d) in x.1.iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
            }
        // The experts of a token are summed in its selection order.
        let sums: Vec<Vec<f32>> = (0..nt).map(|t| {
            let mut sum = vec![0f32; nl];
            for (d, &(_, w)) in ds[t].iter().zip(&sels[t]) { for j in 0..nl { sum[j] += w * d[j]; } }
            sum
        }).collect();
        (sums, shared)
        };
        self.moe_finish(il, sums, shared, nt, device_io, prompt)
    }

    /// The latent sums of a MoE layer: normed, projected back up, and the shared expert's rows added.
    fn moe_finish(&self, il: usize, sums: Vec<Vec<f32>>, shared: Vec<f32>, nt: usize, device_io: bool, prompt: Option<&super::dev::Prompt>) -> Vec<Vec<f32>> {
        let Some((_, _, Ffn::Moe { lat_up, routed_norm, down_sh, .. })) = &self.layers[il].ffn else { unreachable!() };
        let (cfg, nl) = (&self.cfg, self.cfg.latent);
        debug_assert_eq!(sums.len(), nt);
        // The prompt projection consumes contiguous rows. Normalize directly
        // into the upload buffer, avoiding per-token allocations and a concat.
        if device_io && let Some(p) = prompt {
            let mut latent = vec![0.; nt * nl];
            latent.par_chunks_exact_mut(nl).zip(sums.par_iter()).for_each(|(out, sum)| {
                rms_norm_w(sum, routed_norm, cfg.eps, out);
            });
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            p.finish(&d, self.ndev.as_ref().unwrap(), il, lat_up, &latent).expect("NemoChonk prompt output");
            return vec![];
        }
        let mut latent: Vec<Vec<f32>> = sums.par_iter().map(|sum| {
            let mut out = vec![0f32; nl];
            rms_norm_w(sum, routed_norm, cfg.eps, &mut out);
            out
        }).collect();
        let t_m = std::time::Instant::now();
        if device_io {
            let d = crate::deepseek::mat::dev::get().unwrap().lock().unwrap();
            self.ndev.as_ref().unwrap().moe_write(&d, il, lat_up, &latent[0]).expect("NemoChonk device MoE output");
            return vec![];
        }
        let up = matvec_rows(lat_up, &rows_of(&latent));
        M_UP_NS.fetch_add(t_m.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        latent.clear();
        up.par_chunks_exact(lat_up.rows).zip(shared.par_chunks_exact(down_sh.rows)).map(|(u, s)| u.iter().zip(s).map(|(a, b)| a + b).collect()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nemo_balanced_prefix_preserves_all_rows() {
        for base in [65536, 261120] {
            for tail in 0..1024 {
                let len = base + tail;
                let prefix: Vec<_> = balanced_prefix(len).collect();
                assert_eq!(prefix.is_empty(), tail == 0);
                if tail != 0 { assert_eq!(prefix[..2], [1024, 1024]); }
                assert!(prefix.iter().all(|n| (896..=1024).contains(n)));
                let rest = len - prefix.iter().sum::<usize>();
                assert!(rest >= 49152);
                assert_eq!(rest % 1024, 0);
                assert_eq!(prefix.len() + rest / 1024, len.div_ceil(1024));
            }
        }
    }

    #[test]
    fn nemo_prompt_kv_matches_rounded_rows() {
        let n = 257;
        let x: Vec<_> = (0..n*256).map(|i| (i as f32 * 0.031).sin()).collect();
        let y: Vec<_> = x.iter().map(|v| v * 0.00001).collect();
        let norm = (x[..128].to_vec(), x[128..256].to_vec());
        let (mut k, mut v, mut idx) = (vec![42], vec![43], vec![44]);
        let packed = |s: &[f32]| round_f16(s).map(|x| f16::from_f32(x).to_bits()).collect::<Vec<_>>();
        let mut expected = vec![44];
        for row in x[..n*128].chunks_exact(128) {
            let mut tmp = [0.; 128];
            layer_norm(row, &norm.0, &norm.1, 1e-5, &mut tmp);
            expected.extend(packed(&tmp));
        }
        pack_prompt_kv(&mut k, &mut v, &mut idx, &x, &y, &x[..n*128], &norm, 1e-5);
        assert_eq!((k[0], v[0]), (42,43));
        assert_eq!(k[1..], packed(&x));
        assert_eq!(v[1..], packed(&y));
        assert_eq!(idx, expected);
    }

    #[test]
    fn nemo_host_half_preserves_rounded_rows() {
        let mut packed = KvStore::F16(vec![]);
        let mut original = KvStore::F32(vec![]);
        let row: Vec<_> = (0..=u16::MAX).map(f16::from_bits)
            .filter(|x| x.is_finite()).map(f16::to_f32).collect();
        for kv in [&mut packed, &mut original] {
            kv.push_row(&row, false);
            kv.push_row(&row, false);
            assert_eq!(kv.rows(row.len()), 2);
            kv.truncate(row.len());
            assert_eq!(kv.rows(row.len()), 1);
            let restored = kv.materialize(row.len(), false);
            assert!(restored.iter().map(|x| x.to_bits()).eq(row.iter().map(|x| x.to_bits())));
        }
        let q = vec![0.125; 256];
        assert_eq!(packed.dot(7, 256, false, &q), original.dot(7, 256, false, &q));
        let (mut a, mut b) = (q.clone(), q);
        packed.axpy(10, 256, false, 0.75, &mut a);
        original.axpy(10, 256, false, 0.75, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn sparse_half_attention_matches_independent_heads() {
        fn check<const H: usize>(width: usize) {
            let data = |n, f: f32| (0..n).map(|i| (i as f32 * f).sin()).collect::<Vec<_>>();
            let cache = |f| KvStore::F16(data(20 * width, f).into_iter().map(|x| f16::from_f32(x).to_bits()).collect());
            let (k, v) = (cache(0.013), cache(0.017));
            let q = data(H * width, 0.021);
            let keys = [0, 3, 5, 6, 8, 11, 13, 14, 17, 19];
            for n in 1..=keys.len() {
                let keys = &keys[..n];
                let mut got = vec![0.; q.len()];
                attend_group::<H>(&q, &mut got, &k, &v, keys, 0.125);
                for (qh, row) in q.chunks_exact(width).zip(got.chunks_exact(width)) {
                    let mut scores: Vec<_> = keys.iter().map(|&i| k.dot(i as usize, width, false, qh) * 0.125).collect();
                    normalize_scores(&mut scores);
                    let mut expected = vec![0.; width];
                    for (&i, w) in keys.iter().zip(scores) { v.axpy(i as usize, width, false, w, &mut expected); }
                    assert_eq!(row, expected);
                }
            }
        }
        check::<4>(128);
        check::<16>(256);
    }

    #[test]
    fn router_matches_full_sort_at_ties() {
        let p: Vec<_> = (0..256).map(|i| (i * 13 % 16) as f32 / 16.0).collect();
        let b: Vec<_> = (0..256).map(|i| (i % 3) as f32 / 8.0).collect();
        let mut ids: Vec<usize> = (0..256).collect();
        ids.sort_by(|&i, &j| (p[j] + b[j]).total_cmp(&(p[i] + b[i])));
        for n in [0, 1, 8, 24, 255, 256] {
            assert_eq!(top_experts(&p, &b, n), ids[..n]);
        }
    }

    #[test]
    fn f16_runs_as_a_plain_matrix_only() {
        use crate::quant::GgmlType::*;
        assert!(gpu_ok(F16, "vulkan", false) && gpu_ok(F16, "cuda", false));
        assert!(!gpu_ok(F16, "vulkan", true) && !gpu_ok(F16, "cuda", true), "F16 experts have no kernels");
        assert!(gpu_ok(MXFP4, "vulkan", true) && !gpu_ok(MXFP4, "cuda", true) && !gpu_ok(MXFP4, "hip", false));
        assert!(gpu_ok(BF16, "vulkan", true) && gpu_ok(Q4K, "cuda", true));
    }

    #[test]
    fn relu_clamp_squares_the_clamped_value() {
        assert_eq!(relu_sqr(-3.0), 0.0);
        assert!((relu_sqr(2.0) - (16.0f32 * (2.0f32 / 16.0).tanh()).powi(2)).abs() < 1e-6);
        assert!(relu_sqr(1000.0) < 256.0 + 1e-3);
    }

    #[test]
    fn l2_norm_matches_llama_cpp() {
        let mut x = [3.0, 4.0];
        l2_norm(&mut x, 0.0);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn softplus_is_stable() {
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-6);
        assert_eq!(softplus(50.0), 50.0);
        assert!(softplus(-50.0) > 0.0);
    }
}
