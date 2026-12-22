//! Compare Vulkan block scheduling against individual Vulkan operations.
//! cargo run --release --example pixtral_exact -- mmproj.gguf image.png ...
use rusting_strata::vision::{VisionProjector, decode_path, use_gpu};
use std::io::Write;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().expect("projector");
    let inputs: Vec<_> = args.collect();
    anyhow::ensure!(!inputs.is_empty());
    if std::env::var_os("PIXTRAL_EXACT_CHILD").is_some() {
        let p = VisionProjector::open(path.as_ref())?;
        use_gpu(Some("vulkan".into()), 0, 0);
        anyhow::ensure!(rusting_strata::vision::gpu_enabled());
        let mut output = std::io::BufWriter::new(std::io::stdout().lock());
        for file in inputs {
            let img = p.preprocess(&decode_path(file.as_ref())?)?;
            let start = Instant::now();
            let rows = p.encode(&img)?;
            eprintln!("{file:?} {} rows {:?}", rows.len(), start.elapsed());
            output.write_all(&rows.len().to_le_bytes())?;
            for row in rows {
                output.write_all(&row.len().to_le_bytes())?;
                for value in row {
                    anyhow::ensure!(value.is_finite());
                    output.write_all(&value.to_le_bytes())?;
                }
            }
        }
        output.flush()?;
        return Ok(());
    }
    let run = |blocks: &str| -> anyhow::Result<Vec<u8>> {
        let out = std::process::Command::new(std::env::current_exe()?)
            .arg(&path)
            .args(&inputs)
            .env("STRATA_NEMO_VISION_VK", "1")
            .env("STRATA_PIXTRAL_TIMINGS", "1")
            .env("PIXTRAL_EXACT_CHILD", "1")
            .env("STRATA_PIXTRAL_BLOCKS", blocks)
            .output()?;
        let log = String::from_utf8_lossy(&out.stderr);
        eprintln!("blocks={blocks}\n{log}");
        anyhow::ensure!(
            out.status.success() && !log.contains("runs on the CPU") && !log.contains("no GPU")
        );
        if blocks == "1" {
            anyhow::ensure!(log.matches("Pixtral attention /").count() == inputs.len());
        }
        Ok(out.stdout)
    };
    let reference = run("0")?;
    let result = run("1")?;
    anyhow::ensure!(
        !reference.is_empty() && reference == result,
        "FP32 embedding bytes differ"
    );
    println!("Exact match across {} images", inputs.len());
    Ok(())
}
