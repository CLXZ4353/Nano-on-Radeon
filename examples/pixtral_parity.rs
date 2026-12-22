//! STRATA_NEMO_VISION_VK=1 cargo run --release --example pixtral_parity -- mmproj.gguf image.png ...
use rusting_strata::vision::{VisionProjector, decode_path, use_gpu};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    anyhow::ensure!(std::env::var("STRATA_NEMO_VISION_VK").as_deref() == Ok("1"));
    let mut args = std::env::args_os().skip(1);
    let projector = VisionProjector::open(args.next().expect("projector").as_ref())?;
    let inputs: Vec<_> = args.collect();
    anyhow::ensure!(!inputs.is_empty());
    let mut refs = vec![];
    for file in &inputs {
        let img = projector.preprocess(&decode_path(file.as_ref())?)?;
        let t = Instant::now();
        refs.push(projector.encode(&img)?);
        println!("{file:?} CPU {:?}", t.elapsed());
    }
    use_gpu(Some("vulkan".into()), 0, 0);
    anyhow::ensure!(rusting_strata::vision::gpu_enabled());
    for (file, cpu) in inputs.iter().zip(refs) {
        let img = projector.preprocess(&decode_path(file.as_ref())?)?;
        let t = Instant::now();
        let gpu = projector.encode(&img)?;
        anyhow::ensure!(cpu.len() == gpu.len());
        let mut worst = 1.0_f64;
        for (a, b) in cpu.iter().zip(&gpu) {
            anyhow::ensure!(a.len() == b.len());
            let dot = |a: &[f32], b: &[f32]| {
                a.iter()
                    .zip(b)
                    .map(|(&x, &y)| x as f64 * y as f64)
                    .sum::<f64>()
            };
            let cos = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
            anyhow::ensure!(cos.is_finite());
            worst = worst.min(cos);
        }
        println!(
            "{file:?} Vulkan {:?}, {} rows, minimum cosine {worst:.9}",
            t.elapsed(),
            cpu.len()
        );
        anyhow::ensure!(worst > 0.9999);
    }
    Ok(())
}
