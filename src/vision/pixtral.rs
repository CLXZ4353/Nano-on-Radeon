//! Reuse one Vulkan workspace across Pixtral blocks. Keep CPU RMSNorm and
//! SiLU (including exp) so changing the transfer schedule preserves rounding.
use super::*;
use anyhow::ensure;

pub(super) fn blocks(
    b: &dyn Backend,
    model: &ClipModel,
    input: &[f32],
    angles: &[(f32, f32)],
) -> anyhow::Result<Vec<f32>> {
    const D: usize = 2048;
    const FF: usize = 6144;
    let n = input.len() / D;
    ensure!(input.len() == n * D && angles.len() == n * 64);
    let bytes = input.len() * 4;
    // Q, K, V are dead before the FFN, so alias them as one FF-wide buffer.
    // The attention output overwrites the normalized input after QKV projection.
    let a = b.alloc(bytes)?;
    let wide = b.alloc(3 * bytes)?;
    let w = b.alloc(2 * D * FF)?;
    let q = wide.addr();
    let k = q + bytes as u64;
    let v = k + bytes as u64;
    let table = put(
        b,
        &angles.iter().flat_map(|&(s, c)| [s, c]).collect::<Vec<_>>(),
    )?;
    let mut x = input.to_vec();
    let mut tmp = vec![0.; input.len()];
    let mut gate = vec![0.; n * FF];
    let mut up = vec![0.; n * FF];
    let mut times = [std::time::Duration::ZERO; 4];
    for il in 0..model.cfg.n_layer {
        let start = std::time::Instant::now();
        let linear =
            |name: &str, src: u64, dst: u64, cols: usize, rows: usize| -> anyhow::Result<()> {
                let path = format!("v.blk.{il}.{name}");
                let t = model.tensor(&format!("{path}.weight"))?;
                ensure!(
                    t.ty == GgmlType::F16
                        && t.scale == 1.
                        && t.cols == cols
                        && t.rows == rows
                        && t.data.len() == 2 * cols * rows
                        && !model.has(&format!("{path}.bias")),
                    "unsupported {path}"
                );
                b.htod(t.data, &w, 0)?;
                b.pixtral_f32(w.addr(), src, dst, n, rows, cols)
            };
        let norm = |ln: usize, x: &[f32], tmp: &mut [f32]| -> anyhow::Result<()> {
            let weight = model.to_f32(&format!("v.blk.{il}.ln{ln}.weight"))?;
            ensure!(weight.len() == D);
            tmp.par_chunks_mut(D)
                .zip(x.par_chunks(D))
                .for_each(|(o, r)| ops::rms_norm(r, &weight, model.cfg.eps, o));
            b.htod(f32_bytes(tmp), &a, 0)
        };
        norm(1, &x, &mut tmp)?;
        linear("attn_q", a.addr(), q, D, D)?;
        linear("attn_k", a.addr(), k, D, D)?;
        linear("attn_v", a.addr(), v, D, D)?;
        b.pixtral_rope(q, k, table.addr(), n)?;
        b.vit_attn(q, k, v, a.addr(), n, 16, 128, 1. / 128f32.sqrt())?;
        linear("attn_out", a.addr(), q, D, D)?;
        get(b, &wide, &mut tmp)?;
        for (r, &t) in x.iter_mut().zip(&tmp) {
            *r += t;
        }
        times[0] += start.elapsed();
        let start = std::time::Instant::now();
        norm(2, &x, &mut tmp)?;
        linear("ffn_gate", a.addr(), q, D, FF)?;
        get(b, &wide, &mut gate)?;
        linear("ffn_up", a.addr(), q, D, FF)?;
        get(b, &wide, &mut up)?;
        times[1] += start.elapsed();
        let start = std::time::Instant::now();
        gate.par_iter_mut()
            .zip(&up)
            .for_each(|(g, &u)| *g = ops::silu(*g) * u);
        times[2] += start.elapsed();
        let start = std::time::Instant::now();
        b.htod(f32_bytes(&gate), &wide, 0)?;
        linear("ffn_down", q, a.addr(), FF, D)?;
        get(b, &a, &mut tmp)?;
        for (r, &t) in x.iter_mut().zip(&tmp) {
            *r += t;
        }
        times[3] += start.elapsed();
    }
    if std::env::var_os("STRATA_PIXTRAL_TIMINGS").is_some() {
        eprintln!("Pixtral attention / gate+up / SiLU / down: {times:?}");
    }
    Ok(x)
}
