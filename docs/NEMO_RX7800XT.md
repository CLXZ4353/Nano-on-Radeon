# NemoChonk Nano on RX 7800 XT

Measured on 2026-12-21 at commit `c65488c` with the release build, RADV NAVI32
(1002:747e revision c8), Ryzen 7 7800X3D and 30 GiB usable RAM.
The server used NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf with
mmproj-Nano-95B-A7B-F16.gguf, one slot, a 12.4 GB weight budget and
file-backed weights. The packed K/V and index buffers require 2.5 GiB
at 262144 tokens (8 layers × 640 values × 2 bytes × 262144).

## Optimized launcher (2026-12-21)

The RX 7800 XT launcher uses split attention, mixed expert accumulation on
Vulkan and asynchronous router readback. The host stores already rounded
cache values as FP16. The last prefill chunks overlap a pass through all
22,848 MiB of routed weights, including those that can leave VRAM during
decode. These remain file-backed. Disk activity and other RAM users can
affect the result. Set `NEMO_LONG_OPT=0` before launch to skip the launcher
defaults for host FP16, asynchronous routing and the extra warming pass.

| Prompt | Generated | Prefill s | API decode tokens/s | Server tokens/s including finalization |
| --- | ---: | ---: | ---: | ---: |
| 261632, padding | 512 | 769.30 | 53.20 | 52.2 |
| 261632, padding after restart | 512 | 785.67 | 46.22 | 45.5 |
| 261632, retrieval | 55 | 787.73 | 53.44 | 46.1 |

All three requests had zero cached tokens. The padding run tests speed. The
retrieval run returned the three requested codes in order from the start,
middle and end. Eight short text checks and the vision checks allow a
comparison of answers with the previous path. These checks do not prove
equal quality for every task. Floating-point reduction order can change
greedy token sequences. Weights, selection count and context are unchanged.

## Earlier results at c65488c

The earlier build was below 45 tokens/s. Server response timings for
one greedy request per length with a repeated padding token follow.
These tests measure throughput and capacity. They do not measure long-range
retrieval quality or performance on arbitrary prompts.

| Prompt tokens | Cached | Generated | Decode tokens/s |
| ---: | ---: | ---: | ---: |
| 108 | 0 | 256 | 32.67 |
| 261632 | 0 | 512 | 23.35 |

The full request finished at 262144 tokens. Prefill took 810.019 seconds
(322.995 tokens/s). The API reported 21.930 seconds of decode. The server
log including final processing reported 22.11 seconds (23.2 tokens/s).

The Vulkan index microbenchmark at 262144 keys took 0.349 ms per layer
after parallel radix selection, down from 1.403 ms in the initial packed
implementation. It measures scoring, selection, submission and readback
in isolation. All 19 filtered library tests and 8 Vulkan tests passed.
Two 224×224 color images produced Red and Blue in order. The following
text-only request produced seven.

## Sampling and per-chunk measurements (2026-12-22)

The RX 7800 XT launcher uses the [Nano model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
settings (`temperature=1.0`, `top_p=1.0`, `min_p=0.005`) with no top-k cap
or repeat penalty. CLI options override the launcher defaults. API sampling
fields override the server defaults. The checks send seed 42 and leave the
sampling parameters to the server. For comparison with older greedy JSONL
runs, use `tools/bench-nemo-prefill.py --greedy --reference FILE`.

Start a fresh server with timings enabled to measure individual chunks.
Use an idle server because the benchmark reads all new timing lines.

```bash
STRATA_NEMO_CHUNK_TIMINGS=1 tools/mistral5/start.sh
python tools/bench-nemo-262k.py --chunk-log "$HOME/.local/state/mistral5/server-1234.log" --min-prefill 600
```

The check requires 261632 uncached prompt tokens and 512 generated tokens.
It includes the last 512-token prefill chunk. The per-chunk times cover the
model forward pass. The overall rate also covers work outside those calls.
A failing chunk produces a nonzero exit even when the average exceeds 600.
The 45 tok/s decode floor is a smoke test only. Compare against a baseline
with identical sampling, prompt and hardware to assess decode regressions.

## Reproduction

Run from the repository root with the model files in `NEMO_DIR` or the
launcher's default directory. Run GPU tests before starting the server.

```bash
cargo build --offline --release --bin rustingstrata
export STRATA_TEST_TEKKEN_GGUF="${NEMO_DIR:-$HOME/qwen4-strata/models-mistral-gyro}/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf"
cargo test --offline --lib --test nemochonk_dev nemo -- --nocapture --test-threads=1
STRATA_VK_PROF=1 cargo run --offline --example nemo_index_bench
tools/mistral5/start.sh
python tools/check-nemo-text.py
python tools/check-nemo-vision.py
python tools/check-nemo-text.py --long
python tools/bench-nemo-262k.py
```

Each long test occupies the server for about 14 minutes on this system.
It exits with a failure if the token counts differ or decode falls below
45 tokens/s. Verify that the tests report a Vulkan device and the server
reports the expected context at `http://127.0.0.1:1234/health`.
