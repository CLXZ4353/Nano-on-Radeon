# NemoChonk Gyro-M-Fast re-encode on the RX 7800 XT

On 22 December 2026 both files scored **26/34** on BenchMix Hour. The two
seeds repeat the same 17 questions. Equal scores do not establish equivalence.

| File | Seed 173 | Seed 811 | Strict / content | Truncated / empty | Completion tokens | Wall seconds | Decode tok/s | Excluding first request, tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 13 | 13 | 26 / 26 | 7 / 7 | 104319 | 1870.86 | 56.69 | 57.83 |
| Re-encoded | 13 | 13 | 26 / 26 | 8 / 8 | 102517 | 1813.10 | 57.25 | 58.00 |

No request errors. Empty and truncated counts overlap. Both plans and all
request hashes matched. BenchMix score_panel.paired verified the content
scores. The re-encode gained seating and logic and lost cruxeval-o-581 and
closures on 173. It gained logic and lost strings on 811. The earlier saved
original run on 653df6a scored 11 + 14 = 25. It is a historical reference.

The download and checksum overlapped part of the original run. Startup page
faults affected both runs. Treat small throughput differences as inconclusive.
Decode rate divides total decoded tokens by total decode seconds.

## Reproduction

Use RustingStrata a494b3d07810bb4fa99927c7a91d1c0a46eaf691 (local 1.8.7,
Vulkan, 30.55 GiB system memory). Tested binary SHA-256
`e10daab8d8f936c1ce7fa0ca2445e4aa405ded1428fcc246ea8316c57d7c6b10`.
Each directory contains NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf
(27433859552 bytes) and the same mmproj-Nano-95B-A7B-F16.gguf.

- Original SHA-256 `81ef4421a87a6e6abc90345d0811be169908bf44cfe7dc838d1c7f07a6d91a5d`
- [Re-encode](https://huggingface.co/agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF/blob/ddb3861ec756230b28b51713cedb7bf75e09c0ac/NemoChonk-Nano-95B-A7B-Gyro-M-Fast.gguf) SHA-256 `9e396ca74550438af8dccd9d83a289069b014f4eb7f125ef23521a2ebc7f9e8c`

Start one server per file from this repository. Stop it after both seeds.
Use an absolute model directory and a fresh output prefix for each file.

```bash
NEMO_DIR="$MODEL_DIR" NEMO_ADDR=127.0.0.1:18435 NEMO_CTX=262144 \
  NEMO_VISION=1 STRATA_NEMO_RAM=0 bash tools/nemo-7800xt.sh
```

From a separate terminal in the external BenchMix directory, after health
reports ok, run the compact panel with temperature 1, xhigh, top_p 0.95,
top_k 20, min_p 0, 6144 completion tokens and a 150 s request timeout.

```bash
for seed in 173 811; do
  python3 hour.py --out "runs/$prefix-$seed" --label "$prefix" \
    --api http://127.0.0.1:18435/v1 --model NemoChonk-Nano-95B-A7B-Gyro-M-Fast \
    --seed "$seed"
done
# After both variants, with prefix=old and prefix=new respectively
python3 "$REPO/tools/compare-nemo-hour.py" runs/old runs/new
for seed in 173 811; do
  python3 score_panel.py "runs/old-$seed" "runs/new-$seed"
done
```

## Storage-read gate

Commit c65488c5 made host weights file-backed to leave room for KV growth.
The warmer skips GPU-resident pairs (src/nemochonk/forward.rs). Linux can
reclaim file pages. A GPU cache miss can later require a storage read.
The new server's read_bytes rose from 29504491520 to 38273892352 over
the two panels. The original server also read data after the download ended.
These process counters include all files and do not identify individual tensors.

Repeat with STRATA_NEMO_RAM=1, preserving context and vision. Run the
following after startup on an isolated server, substituting its PID.
The checker fails on client failure, additional reads or major faults.

```bash
NEMO_ADDR=127.0.0.1:18435 python3 tools/check-nemo-reads.py "$pid" \
  python3 tools/check-nemo-vision.py
```

The loader copied 23478 MiB into private RAM. Seed 173 strings returned
280 in 4472 tokens with 14096 reasoning characters, matching the recorded
fields. This single replay incurred 3653632 read bytes and 32 major faults.
The red, blue and text control requests incurred 5805772800 read bytes
and 44041 major faults. Responses were Orange, Blue and seven.

After vision, the same text request still answered 280 but used 2348 tokens,
with 262144 further read bytes and three major faults. In a separate fresh
default-mode server the vision test returned Red, Blue and seven and read
713523200 bytes, with 12717 major faults. These single trials had different
request histories and page-cache state. They do not establish causality.

**Gate failed.** Keep the launcher unchanged. The configured 262144 context
was verified through health. A full-window test was skipped after the short
tests failed. All runs used FP16 host KV. Eight attention layers store 256 K,
256 V and 128 index values per token. A complete host copy at 262144 tokens
would take 2.50 GiB at FP16 or 1.26 GiB at INT8 including three two-byte
scales per layer and token. These exclude device copies, allocation slack
and workspace. INT8 was not tested and changes precision.

## Adaptive split residency and cached turns (22 December 2026)

The desktop start and stop scripts now default to the re-encode in
`~/Desktop/mistral5/ddb3861`. Override NEMO_DIR for another model directory.
The launcher enables STRATA_NEMO_TURNS=1. Setting it to 0 restores the prior
turn handling. An exact prefix can stay in the GPU's FP16 cache. If a tool
client edits the assistant reply, the server can restore the recurrent state
at the preceding tool prompt only when all tokens through that boundary
match. With cached turns enabled, ordinary chats also save the last prompt
boundary. An appended image can reuse earlier text. An image in the reused
prefix must match at every projected embedding position. The vision encoder runs on cache misses. Changed images inside both candidate prefixes
or changed system prompts require fresh processing.

Run `python3 tools/check-nemo-image-cache.py` with Pillow on an idle
local server to check added, repeated and replaced images against cold replies.
The benchmark numbers below predate this change.

Split residency is enabled by default. Some short tests recorded usage
accounting reads. To opt out for one launch, use STRATA_NEMO_SPLIT=0.

```bash
~/Desktop/mistral5/start.sh
```

This enables STRATA_NEMO_RAM=1 and disables Mesa's disk shader cache.
Allow 24.93 GiB of available host RAM at startup for this file. The loader
copies experts and embeddings, releases whole private pages of GPU-resident
pairs, and copies the projector into RAM. Before replacing either GPU matrix,
the cache restores the compressed pair to host RAM. This keeps adaptive
admissions and the original precision. The tested RX 7800 XT released
6067 MiB across 3826 pairs and retained 3184 MiB of vision weights.
A cold start can take several minutes. Runtime library pages are locked
subject to the OS limit. Usage accounting still persists to disk, and on
Linux can retain an empty usage.json.tmp for the next atomic exchange.

Final local binary SHA-256
`10226b5110cf93396d0b09bd1a7a16407202f4bbc476d2fbce692f2d235d5c19`.
All results below use the same re-encode. The optimized run used split
residency and cached turns, 262144 context, vision, no draft, and FP16 KV.
STRATA_NEMO_CHUNK_TIMINGS=1 and STRATA_NEMO_IO_TRACE=1 enabled diagnostics.

| Hour, seeds 173 and 811 | Original runtime | Optimized |
|---|---:|---:|
| Strict and content | 26/34 | 26/34 |
| Completion tokens | 102517 | 102517 |
| Truncations | 8 | 8 |
| Prefill tok/s | 168.73 | 271.58 |
| Decode tok/s | 57.25 | 55.68 |
| Wall seconds | 1813.10 | 1855.07 |

All 34 request hashes, visible answers, finish reasons, token counts and
reasoning lengths matched. Reasoning text was not compared. Prefill uses
3758 prompt tokens divided by aggregate prefill time estimated from logged
rates. Both seeds separately measured zero read bytes and zero major faults.

The full uncached 261632 + 512 token test reached 710.09 prompt and 47.24
decode tok/s with zero reads. Vision checks passed before and after it.
With 16384 padding tokens the tool result reused 16513/16521 tokens
(190.56 ms vs 19204.91 ms cold). The follow-up reused 16533/16550
(204.72 ms vs 19245.30 ms). These replies matched cold visible replies.
The short test with omitted reasoning reused 2151/2169 tokens. Changing the
system prefix forced zero reuse. These checks cover one conversation and
a synthetic tool, and do not prove equivalence for all workloads.

Across the short checks the server read 16 KiB for vision, 8 KiB for the
tool conversation and 4 KiB when reasoning was omitted. The diagnostic
counters accounted for those reads inside usage updates. No major faults
occurred. The long agent test and post-context vision check read zero bytes.

For reproduction on an idle server export NEMO_ADDR=127.0.0.1:1234.
Run the following clients with the server PID in the pid variable.
The read checker returns nonzero for any measured read or client failure.

```bash
python3 tools/check-nemo-reads.py "$pid" python3 tools/check-nemo-agent-cache.py
python3 tools/check-nemo-reads.py "$pid" python3 tools/check-nemo-agent-cache.py --omit-reasoning
python3 tools/check-nemo-reads.py "$pid" python3 tools/check-nemo-agent-cache.py --padding 16384
python3 tools/check-nemo-reads.py "$pid" python3 tools/bench-nemo-262k.py
```

The recorded runs used fresh servers for the vision/full-window series,
the agent series and Hour. Local artifacts are in the model directory's
verified-vision, verified-agent and verified-hour folders and BenchMix
runs/gyro-ddb3861-verified-hour-{173,811}.

## Pixtral image reuse and Vulkan (22 December 2026)

With cached turns, Nemo keeps a per-model LRU of source bytes and projected
FP32 rows in host memory. Identical encoded bytes can hit across requests
even after text KV resets. The shared server cache retains image bytes until
eviction or model unload. Set STRATA_NEMO_IMAGE_CACHE_MIB=0 to disable or
override the default 512 MiB payload budget. Allocation overhead and active
prompt rows are separate. Changed URLs are resolved before comparison.

The RX 7800 XT launcher enables STRATA_NEMO_VISION_VK=1. Use 0 for the
previous encoder path. The Vulkan shader expands original F16 weights,
keeps activations and accumulation in F32 and uses scalar F32 attention.
Floating point ordering differs from CPU. Resolution and patch layout are
unchanged. Check per-row cosine with a local projector and test images:

```bash
STRATA_NEMO_VISION_VK=1 cargo run --release --example pixtral_parity -- "$NEMO_DIR/mmproj-Nano-95B-A7B-F16.gguf" image.png
```

On synthetic text and shapes at 1920x1080 the minimum row cosine was
0.999997785. A separate 1920x1080 red/blue rectangle chat measured
54.37 / 55.49 / 53.33 seconds before and 27.20 / 0.83 / 0.28 seconds after
(end to end, first request and two follow-ups). Compilation overlapped part
of the baseline follow-ups. All three visible answers matched. These are
single runs, not general accuracy or latency guarantees.

## Reusing Pixtral Vulkan buffers

For the 2048-wide Pixtral encoder (16 heads of 128, FFN 6144, adjacent
RoPE pairs), the Vulkan launcher now reuses a workspace for all 30 blocks.
The attention projections, rotation and attention output stay on the GPU.
The FFN reuses the QKV allocation. RMSNorm and SiLU remain on CPU to
preserve rounding. Set STRATA_PIXTRAL_BLOCKS=0 to use individual operations
or STRATA_PIXTRAL_ATTN=0 to disable only the specialized attention shader.
Set STRATA_PIXTRAL_TIMINGS=1 to log per-stage totals for the block path.

To compare every FP32 output byte with the previous Vulkan path, run

```bash
cargo run --release --example pixtral_exact -- "$NEMO_DIR/mmproj-Nano-95B-A7B-F16.gguf" image.png other.png
```

On the RX 7800 XT, the comparison matched all 2199 rows on synthetic
352x224, 413x725 and 1920x1080 images. The 1920x1080 image ran last on
both paths and took 23.55 s and 13.27 s respectively for encoding alone.
These single trials compare Vulkan implementations on one machine.
