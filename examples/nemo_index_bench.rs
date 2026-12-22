//! Measure one sparse index lookup on Vulkan, including submission and readback.
//! cargo run --example nemo_index_bench
use rusting_strata::{backend::Backend, vulkan::Vk};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let vk = Vk::new(0)?;
    let g: &dyn Backend = &vk;
    for n in [8192, 65536, 262144] {
        let q = g.zeros::<f32>(512)?;
        let w = g.zeros::<f32>(4)?;
        let k = g.zeros::<u16>(128 * n)?;
        let scores = g.zeros::<u32>(n + 65538)?;
        let ids = g.zeros::<u32>(2048)?;
        let mut seed = 41_u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) / 2147483648.0
        };
        g.put(&(0..512).map(|_| random()).collect::<Vec<_>>(), &q, 0)?;
        g.put(&[1f32, -0.5, 0.7, 0.6], &w, 0)?;
        let keys: Vec<u16> = (0..128 * n)
            .map(|_| half::f16::from_f32(random()).to_bits())
            .collect();
        g.put(&keys, &k, 0)?;
        let run = || -> anyhow::Result<()> {
            g.nemo_select_half(
                q.addr(),
                w.addr(),
                k.addr(),
                scores.addr(),
                ids.addr(),
                1,
                n,
                1.0 / 512f32.sqrt(),
            )?;
            g.get::<u32>(&ids, 0, 2048)?;
            Ok(())
        };
        for _ in 0..10 {
            run()?;
        }
        let start = Instant::now();
        for _ in 0..100 {
            run()?;
        }
        println!(
            "{n} keys: {:.3} ms per layer",
            start.elapsed().as_secs_f64() * 10.
        );
    }
    Ok(())
}
