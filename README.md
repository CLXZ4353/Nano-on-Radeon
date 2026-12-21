# RustingStrata

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)

RustingStrata is a pure-Rust inference engine for GGUF models, built for MoE models that do not fit in VRAM. Experts
that do not fit in VRAM run on the CPU at the same time as the GPU work. It runs on CUDA and Vulkan with no C++ build
step and no ggml, and it has a chat page and an OpenAI-compatible server.

Supported models: Qwen3, Qwen3-Next, Qwen3.5/3.6, Qwen3.8-Flash-Next, Qwen4-35B-A3B, MiniCPM5, Recursive Flint, Gemma 4,
DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4-flash, Inkling 2 Mini, Kolibri 1.1, GigaChat 4, NemoChonk Nano and Ternary Bonsai 2. The GGUF
types and the notes for each model are in [docs/MODELS.md](docs/MODELS.md).

Version 1.8.6.

## Mistral Nano on the Radeon RX 7800 XT

This Linux profile runs **NemoChonk-Nano-95B-A7B-Gyro-M-Fast** with one
262,144-token slot. In two full-window runs the final 512 tokens decoded at
**53.20 and 46.22 tokens/s**. Both started with 261,632 uncached prompt
tokens. These are averages on the setup below. The lower result followed a
server restart. Disk pressure, expert reuse and prompt content affect speed.

### Hardware and launch

- Radeon RX 7800 XT, 16 GiB VRAM, Vulkan RADV NAVI32 (Mesa 26.3.2)
- Ryzen 7 7800X3D, 30 GiB usable RAM, Kingston SA400S37480G SATA SSD
- Arch Linux, kernel 7.3.9-zen1-1-zen, Rust 1.100.1, release build
- 12.4 GB GPU weight budget, file-backed GGUF, one request at a time
- FP16 Pixtral projector loaded during measurement, text prompts, no draft model

Build in the checkout root. Set `NEMO_DIR` to a directory containing
`NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf` and, for image input,
`mmproj-Nano-95B-A7B-F16.gguf`. Weights are supplied separately.

```bash
cargo build --release --bin rustingstrata
export NEMO_DIR="$HOME/qwen4-strata/models-mistral-gyro"
export NEMO_ADDR=127.0.0.1:1234
tools/nemo-7800xt.sh
```

Check `curl http://127.0.0.1:1234/health` from another terminal. Look for
`status=ok` and `max_context=262144`. Send OpenAI-compatible requests to
`/v1/chat/completions`. The foreground launcher defaults to port 1235 if
`NEMO_ADDR` is unset. Set `NEMO_VISION=0` to skip the projector. The optional
desktop helpers in `tools/mistral5/` assume a checkout at
`$HOME/rustingstrata-fix`, the model directory above and port 1234.

### Where the time went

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

### Full-window measurements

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

## Numbers

Qwen3.6-35B-A3B on an RTX 3060 12 GB (Ryzen 5 7600X, 32 GB RAM), CUDA, greedy, against llama.cpp tuned for the same
file. Neither file fits in VRAM.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), decode after a 4K prompt | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, prefill of a 4K prompt | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), decode after a 4K prompt | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, prefill of a 4K prompt | 2216 tok/s | ~2236 |

### Many users at once

`serve --parallel N` decodes the requests together in one batched forward (CUDA). The table is total decode tok/s on
the same machine. The load script is `tools/loadtest.py`: N streamed chats at once, 128 reply tokens each, greedy.

| Clients | Qwen3-4B, RustingStrata (Q4_K_M) | Qwen3-4B, vLLM 0.33 (bf16) | Qwen3.6-35B-A3B UD-Q5_K_M, RustingStrata |
|---:|---:|---:|---:|
| 1 | 91.3 | 36.7 | 49.0 |
| 4 | 228.1 | 139.9 | 88.9 |
| 16 | 799.0 | 520.1 | 100.7 |
| 64 | 1698 | 1688-1765 | 129.3 |

- vLLM runs bf16 weights and RustingStrata runs Q4_K_M, so the Qwen3-4B columns are not like for like.
- The 27 GB MoE file does not fit on the 12 GB card, so vLLM was not run on it.
- The MoE column moves by about 30% between runs on this machine.

The method, Vulkan, the other models and the quality checks are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Install

```powershell
# Windows: installs to %LOCALAPPDATA%\Programs\RustingStrata, adds it to PATH, makes a Start menu entry
irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 | iex
```

```bash
# Linux x86_64: installs to ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh

# Arch Linux (AUR)
yay -S rustingstrata-bin

# From source (Rust 2024 edition; on Windows install the Visual Studio C++ Build Tools first)
cargo build --release    # the binary is target/release/rustingstrata
```

Binaries are also on the [releases page](https://github.com/RustingStudio/RustingStrata/releases).

`rustingstrata update` replaces the binary with the newest release. `rustingstrata update --check` only says whether
one is out, and `serve` prints a line at start when one is. A binary from a package manager (the AUR package) is
updated with that package manager.

### GPU requirements

`--gpu` picks CUDA when it loads, else Vulkan. `--backend cuda`, `--backend vulkan` or `--backend hip` chooses one.

| Backend | Needs |
|---|---|
| CUDA | An NVIDIA driver with the CUDA NVRTC library. Pascal (sm_61), Volta (sm_70), Turing (sm_75) and Ampere or newer (sm_80+). |
| Vulkan | A Vulkan 1.3 driver with int8/16/64 and subgroup size 32 or a fixed 64. shaderFloat64 is used where present; without it (Intel Arc) the FP64-free kernel variants run, see [docs/INTEL_ARC.md](docs/INTEL_ARC.md). |
| HIP | A ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`). Experimental: see [docs/HIP.md](docs/HIP.md). |

- The first CUDA run compiles the kernels (~15 s) and caches them. HIP compiles for the card's `gfx` target on first
  use.
- CUDA 13 dropped Pascal and Volta, so a P40 or a V100 needs the 12.x toolkit. Maxwell and older cards use Vulkan.
- NVRTC is found by name: `libnvrtc.so`, or `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll` on Windows (on `PATH` or
  under `%CUDA_PATH%\bin`). `STRATA_NVRTC` names another file. Without NVRTC the run falls back to Vulkan.
- A Vulkan driver without one of the features is refused at start, with the list of what it lacks.
- A user runs Inkling 2 Mini on an Intel Arc B580 with Vulkan.

Every GPU tried so far is in [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md).

### Uninstall

Delete the binary and the data folders. The models folder can be large: keep it if other tools use the files.

```bash
rm ~/.local/bin/rustingstrata           # AUR: yay -R rustingstrata-bin
rm -r ~/.cache/rusting_strata           # kernels, calibration, expert profiles
rm -r ~/.local/share/rusting_strata     # downloaded models, usage stats
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata", "$env:LOCALAPPDATA\rusting_strata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` and `--models-dir` move these folders: delete them where you pointed them. Models
that the chat page found in the Hugging Face or llama.cpp cache stay there.

## Quick start

Run `rustingstrata` with no arguments, or double-click `rustingstrata.exe` on Windows. It starts a server on
http://127.0.0.1:8080 and opens the chat page. The chat page downloads models from Hugging Face and switches between
the models in your models folder.

Any app that takes an OpenAI-compatible address can use `http://127.0.0.1:8080/v1` (Open WebUI, Jan, SillyTavern,
code editors).

`rustingstrata interface` asks a few questions in the terminal, prints the command they make and runs it.

With flags:

```bash
M=path/to/model.gguf

rustingstrata serve --gpu --open               # the chat page; it downloads models
rustingstrata calibrate --model $M --dry-run   # preview what calibrate will measure
rustingstrata calibrate --model $M             # once per model and machine: finds the fastest settings
rustingstrata chat --model $M --gpu            # --think false turns thinking off, --temp 0.7 samples
rustingstrata generate --model $M --gpu --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --gpu --addr 127.0.0.1:8080
rustingstrata serve --model $M --gpu --pretty --graph --status-interval 250ms   # live metrics and speed graphs
rustingstrata bench --model $M --gpu --pp 512,4096 --tg 128
```

Without `--gpu` the model runs on the CPU reference, which is slow and meant for checking. On a machine without a
usable GPU, use `--fast-cpu`. DeepSeek, GLM, Hy4 and Inkling 2 open the GPU by themselves.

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
