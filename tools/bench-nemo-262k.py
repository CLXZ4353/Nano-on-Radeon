"""Measure server-side decode on the final 512 tokens of a 262144-token window."""
import argparse
import json
from pathlib import Path
import re
import os
import urllib.request

ADDRESS = os.getenv("NEMO_ADDR", "127.0.0.1:1234")
CTX, OUTPUT = 262144, 512


def request(repeats, limit):
    prompt = (" blue" * repeats + "\nIgnore the padding. Count upwards from 1 to 5000 "
              "in decimal, separated by commas. Do not abbreviate or stop early.")
    body = dict(model="NemoChonk-Nano-95B-A7B-Gyro-M-Fast",
                messages=[dict(role="user", content=prompt)],
                seed=42, reasoning_effort="low", max_tokens=limit)
    req = urllib.request.Request(f"http://{ADDRESS}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=86400) as response:
        return json.load(response)


def chunk_rates(log, expected):
    rows = re.findall(r"NEMO_PREFILL start=(\d+) tokens=(\d+) ns=(\d+)", log)
    rates = []
    position = 0
    for start, count, ns in rows:
        start, count, ns = int(start), int(count), int(ns)
        if start != position or count <= 0 or ns <= 0:
            raise SystemExit(f"Invalid chunk at {position}: {start}, {count}, {ns}")
        rates.append(dict(start=start, tokens=count, tps=count * 1e9 / ns))
        position += count
    if position != expected:
        raise SystemExit(f"Chunk timings cover {position} of {expected} prompt tokens")
    return rates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk-log", type=Path,
                        help="Server log with STRATA_NEMO_CHUNK_TIMINGS=1, use an idle server")
    parser.add_argument("--min-prefill", type=float, help="Require this rate for every chunk and overall")
    args = parser.parse_args()
    if args.min_prefill is not None and not args.chunk_log:
        parser.error("--min-prefill requires --chunk-log")
    # Calibrate template overhead and tokenizer behavior before the expensive run.
    a, b = [request(n, 1)["usage"]["prompt_tokens"] for n in (32, 96)]
    if b - a != 64:
        raise SystemExit("Padding is not one token per repeat")
    if args.chunk_log:
        offset = args.chunk_log.stat().st_size
    data = request(CTX - OUTPUT - a + 32, OUTPUT)
    usage, timings = data["usage"], data["timings"]
    report = dict(usage=usage, timings=timings)
    if args.chunk_log:
        with args.chunk_log.open("rb") as stream:
            stream.seek(offset)
            chunks = chunk_rates(stream.read().decode(errors="replace"), CTX - OUTPUT)
        report.update(chunks=chunks, slowest=min(chunks, key=lambda row: row["tps"]))
    print(json.dumps(report, indent=2))
    if timings["cache_n"] != 0:
        raise SystemExit("Prompt was cached")
    if args.min_prefill is not None and min(timings["prompt_per_second"], report["slowest"]["tps"]) < args.min_prefill:
        raise SystemExit(f"Prefill below {args.min_prefill} tok/s")
    if usage["prompt_tokens"] != CTX - OUTPUT or usage["completion_tokens"] != OUTPUT:
        raise SystemExit("Incomplete 262144-token test")
    if not timings["predicted_per_second"] >= 45:
        raise SystemExit("Decode below 45 tok/s")


if __name__ == "__main__":
    main()
