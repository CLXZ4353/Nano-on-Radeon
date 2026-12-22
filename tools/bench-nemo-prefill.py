"""Measure uncached Nano prefill and compare seeded responses across launches."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request


def cases():
    for n in (128, 1024, 4096, 8192, 4096):
        yield ("padding", " blue" * n + "\nIgnore the padding. Count upwards from 1 to 5000 "
               "in decimal, separated by commas. Do not abbreviate or stop early.", 16)
    records = "\n".join(f"Record {i}: route {i*73%1937}, station {i*31%241}." for i in range(250))
    yield "records", records + "\nReturn only the route and station numbers for record 174.", 192
    source = (Path(__file__).resolve().parents[1] / "src/nemochonk/chat.rs").read_text()
    yield "rust", source[:18000] + "\nSummarize in Italian the purpose and the implementation of this Rust module.", 128
    zones = "\n".join(f"Zone {i} has a signal strength of {i*97%10001} units." for i in range(1700))
    yield "zones", zones + "\nGive only the value of the signal strength in zone 701.", 128
    yield "decode", "Write Python code that implements an LRU cache from scratch. Explain each function.", 512


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Compare against a previous JSONL run")
    parser.add_argument("--greedy", action="store_true", help="Use temperature zero for legacy parity tests")
    args = parser.parse_args()
    address = os.getenv("NEMO_ADDR", "127.0.0.1:1234")
    ref = None
    if args.reference:
        ref = [json.loads(row) for row in args.reference.read_text().splitlines()]
        if len(ref) != len(list(cases())):
            raise SystemExit("Incomplete reference")
    differences = []
    for i, (name, prompt, limit) in enumerate(cases()):
        body = dict(model="NemoChonk-Nano-95B-A7B-Gyro-M-Fast", **({"temperature": 0} if args.greedy else {"seed": 42}),
                    max_tokens=limit, reasoning_effort="low",
                    messages=[dict(role="user", content=prompt)])
        req = urllib.request.Request(f"http://{address}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as response:
            data = json.load(response)
        t = data["timings"]
        if t["cache_n"] != 0:
            raise SystemExit(f"{name} reused {t['cache_n']} tokens")
        row = dict(case=name, request_sha256=hashlib.sha256(req.data).hexdigest(), timings=t, choices=data["choices"])
        print(json.dumps(row), flush=True)
        if ref is not None and (ref[i]["case"] != name or ref[i]["request_sha256"] != row["request_sha256"]
                                or ref[i]["choices"] != row["choices"]
                                or ref[i]["timings"]["prompt_n"] != t["prompt_n"]):
            differences.append((i, name))
    if differences:
        raise SystemExit(f"Response or prompt size changed in {differences}")


if __name__ == "__main__":
    main()
