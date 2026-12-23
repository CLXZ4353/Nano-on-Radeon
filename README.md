# Nano on Radeon

![Rust](https://img.shields.io/badge/Rust-native-292524) ![Vulkan](https://img.shields.io/badge/Vulkan-RADV-A41E22) ![Context](https://img.shields.io/badge/context-262%2C144-146B63)

**Run Mistral Nano locally on AMD Radeon GPUs.** This independent fork of
[RustingStrata](https://github.com/RustingStudio/RustingStrata) focuses on long-context
GGUF inference on Linux. It splits a 95B mixture-of-experts model between system RAM
and VRAM and serves text and images through an OpenAI-compatible endpoint.

[Get started](#hardware-and-launch) · [Measurements](#full-window-measurements) · [Implementation](#where-the-time-went) · [License](#license)

| Full-window decode | Context used | Hardware |
| :--- | :--- | :--- |
| **46.22–53.20 tokens/s** | 261,632 input + 512 output | 16 GiB Radeon · 8-core CPU · 30 GiB usable RAM |

Two measured runs, one slot, no cached prompt tokens. Prompt processing took
about 13 minutes per run. These figures describe the setup below, not a speed
guarantee on other prompts or hardware.

## Why this fork?

Choose this branch for the Radeon Vulkan launch profile, packed long-context
attention, asynchronous Vulkan routing, CPU/GPU expert execution and Pixtral
image input. For general releases and the latest upstream models, visit
[RustingStudio](https://github.com/RustingStudio/RustingStrata).

**Uses RustingStrata by Vasyl Trefilov.** This independently maintained version
is based on [upstream 580833b](https://github.com/RustingStudio/RustingStrata/commit/580833b7019968843660a7e52a5a76896325f77f).
The original author does not maintain this fork.

## Hardware and launch

The launcher uses Vulkan by default and lets the engine size the GPU weight
budget from available VRAM. Set `STRATA_DS_GPU_EXPERTS` to override the
budget in decimal GB. System RAM, context size and the vision projector
also affect whether the model fits. Set `NEMO_CTX` to reduce context size.
HIP is optional with `NEMO_BACKEND=hip` and an installed HIP runtime.

The measurements above used this configuration.

- AMD Radeon RDNA 3 GPU with 16 GiB VRAM, Vulkan via Mesa RADV
- AMD x86-64 CPU with 8 cores and 16 threads, 30 GiB usable RAM, SATA SSD
- Linux x86-64, Rust release build
- 12.4 GB GPU weight budget, file-backed GGUF, one request at a time
- FP16 Pixtral projector loaded during measurement, text prompts, no draft model

Build from this branch with Git and Rust installed and a working Vulkan driver. Set `NEMO_DIR` to a directory containing
`NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf` and, for image input,
`mmproj-Nano-95B-A7B-F16.gguf`. Weights are supplied separately.

```bash
git clone https://github.com/CLXZ4353/Nano-on-Radeon.git
cd Nano-on-Radeon
cargo build --release --bin rustingstrata
export NEMO_DIR="$HOME/models/mistral-nano"
export NEMO_ADDR=127.0.0.1:1234
export STRATA_NEMO_TURNS=1
tools/nemo-radeon.sh
```

Check `curl http://127.0.0.1:1234/health` from another terminal. Look for
`status=ok` and `max_context=262144`. Send OpenAI-compatible requests to
`/v1/chat/completions`. The foreground launcher defaults to port 1235 if
`NEMO_ADDR` is unset. Set `NEMO_VISION=0` to skip the projector. The optional
desktop helpers in `tools/mistral5/` use port 1234 and expect both GGUF files in
`$HOME/models/mistral-nano` unless you set `NEMO_DIR`. The desktop
launcher enables cached turns and split residency by default. Allow about
25 GiB of available host RAM at startup or set `STRATA_NEMO_SPLIT=0`.

### Cached turns with images

With `STRATA_NEMO_TURNS=1`, adding an image can reuse earlier text. Subsequent
turns can reuse the same history when tokens and projected image rows match.
The server reuses FP32 projections for byte-identical images, even after
a text cache reset. Editing or removing earlier images can require a full
prefill. The per-model cache retains image bytes and projections in RAM
across requests. Set `STRATA_NEMO_IMAGE_CACHE_MIB=0` to disable it or
set a different memory budget (default 512 MiB with cached turns).

The Radeon launcher enables Vulkan Pixtral encoding by default. In a local
1920×1080 test, reusing GPU buffers and optimizing attention reduced encoding
time from 23.55 to 13.27 seconds. All 2,199 projected rows across three test
images matched the previous Vulkan implementation bit for bit. Set
`STRATA_PIXTRAL_BLOCKS=0` to use that previous path.

Run `python3 tools/check-nemo-image-cache.py` with Pillow against an idle
server on port 1234. See the [benchmark report](docs/NEMO-HOUR.md) for
the re-encoded model, memory settings and cache measurements.

## Where the time went

1. **Sparse attention.** The packed FP16 key, value and index buffers occupy
   2.5 GiB at 262,144 positions (8 layers × 640 values × 2 bytes × 262,144).
   Prefill and decode reuse the device buffers. Parallel radix selection
   reduced the isolated 262,144-key lookup from 1.403 to 0.349 ms per layer.
   For single-token attention, 32 workgroups per head each compute a partial
   softmax. A second dispatch merges the maxima, sums and weighted values
   with a common normalization. Selection still uses up to 2,048 keys.
2. **Mixture of experts.** The router writes scores and latent activations
   to coherent host-visible memory. A Vulkan timeline signal lets the CPU
   wait for that dispatch while the GPU processes the mixer and shared
   expert. CPU workers handle weights outside VRAM. A shader gathers the
   ten routed outputs, applies their weights and RMS normalization, and
   leaves the final projection on the GPU.
3. **Memory pressure.** The host keeps already FP16-rounded cache values
   in 16 bits instead of expanded FP32, saving 2.5 GiB at full context.
   For prompts of at least 65,536 tokens, a worker touches mapped expert
   pages during the last roughly 16,384 prefill tokens. The pass covers
   22,848 MiB on this model, including experts currently in VRAM. Those
   experts can be evicted during decode and immediately needed on the CPU.
   The OS remains free to reclaim the pages.

## Full-window measurements

The prompt repeated a single padding token and requested a long count,
with greedy sampling and low reasoning effort. The API reports decode
separately from prompt processing. Each row is a separate run. File cache
state varied, so the differences are observations rather than isolated
kernel speedups.

| Configuration | Prefill seconds | API decode tokens/s |
| --- | ---: | ---: |
| Packed Vulkan cache and radix selection, earlier baseline | 810.02 | 23.35 |
| Split attention and mixed expert finalization | 775.44 | 30.07 |
| Above plus warming only nonresident experts | 798.12 | 36.49 |
| Split and mixed path with FP16 host cache alone | 786.13 | 37.46 |
| Async routing, FP16 host cache and all-expert warming | 769.30 | 53.20 |
| Same settings after restart | 785.67 | 46.22 |

An intermediate async build that warmed only nonresident experts reached
53.10 tokens/s once but fell to 18.76 on repetition. This motivated the
all-expert pass. Including server finalization, the final two full-window
runs measured 52.2 and 45.5 tokens/s. Setting `NEMO_LONG_OPT=0` skips the
launcher defaults for `STRATA_NEMO_ASYNC_ROUTE`, `STRATA_NEMO_HOST_HALF`
and `STRATA_NEMO_REWARM`. It leaves the split and mixed kernels enabled.

A separate 261,632-token retrieval prompt placed three codes at the start,
middle and end. The model returned all three in order (55 generated tokens,
53.44 tokens/s). Eight short text answers and three vision/text checks
matched the reference answers. The counting run exhausted its generation
budget in reasoning, so it only measures throughput. The profile keeps the
original model weights and cache precision. Floating-point reduction order
can change individual generations. These checks do not establish equivalent
quality on every task.

## Try the API

With the server running on port 1234, send a request from a second terminal.

```bash
curl -sS http://127.0.0.1:1234/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "NemoChonk-Nano-95B-A7B-Gyro-M-Fast",
    "messages": [{"role":"user","content":"Explain sparse attention in two sentences."}],
    "reasoning_effort": "low",
    "max_tokens": 512
  }'
```

## Source map

| Area | Source |
| --- | --- |
| Radeon profile | [Launcher](tools/nemo-radeon.sh) |
| Host cache and routing | [Forward pass](src/nemochonk/forward.rs) |
| GPU execution | [Device operations](src/nemochonk/dev.rs) |
| Sparse attention | [Parallel softmax](src/vulkan/shaders/nemo_split.comp) |
| Expert accumulation | [Vulkan shader](src/vulkan/shaders/nemo_finish.comp) |

The following documents cover the inherited engine. Upstream installation
scripts and release binaries may differ from this fork. Use the source build
above for the measured configuration.

## Docs

- [USAGE.md](docs/USAGE.md): every command and flag, the chat page, the server API, prompt caching, several GPUs.
- [MODELS.md](docs/MODELS.md): supported models and GGUF types, and the notes for each model.
- [HOSTING.md](docs/HOSTING.md): running a server for other people.
- [RPC.md](docs/RPC.md): running the first layers on a GPU in another machine.
- [CALIBRATION.md](docs/CALIBRATION.md): `rustingstrata calibrate` and the file it writes.
- [BENCHMARKS.md](docs/BENCHMARKS.md): every model against llama.cpp. Older runs are in the
  [benchmark history](docs/README.md#benchmark-history).
- [SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md), [AMD.md](docs/AMD.md), [HIP.md](docs/HIP.md): the GPUs tried so far,
  AMD notes, the HIP backend.
- [VISION.md](docs/VISION.md): image input. [LORA.md](docs/LORA.md): LoRA adapters.
- [ROADMAP.md](ROADMAP.md): what is planned. Ideas from users are welcome.

## Development

```bash
cargo build --release
cargo test --release      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python -I tools/parity.py $M --extra=--gpu --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.

The command line is in `src/main.rs`, the HTTP server in `src/serve.rs`, the CPU reference forward in `src/model.rs`
and the GPU forward in `src/gpu_model.rs`. The GPU backends are `src/cuda/`, `src/vulkan/` and `src/hip/`.

## License

RustingStrata is released under the [RustingStrata License 1.0](LICENSE.md). You may use, modify and distribute it,
including for commercial services, as long as you keep the license and credit Vasyl Trefilov as the original author.
You may not sell RustingStrata itself.
