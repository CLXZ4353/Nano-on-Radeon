"""Measure non-streaming throughput including prefill on the local server."""
import json
import os
import sys
import time
import urllib.request

address = os.environ.get("NEMO_ADDR", "127.0.0.1:1235")
cases = [
    ("essay", "Write a detailed essay about the history of computing.", 800),
    ("code", "Write a Python LRU cache class. Only code.", 600),
    ("numbers", "Repeat the following list of numbers, separated by commas, as many times as needed to reach your limit: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.", 400),
]
if "--warm" in sys.argv:
    cases += [cases[-1]] * 3
for label, prompt, limit in cases:
    body = dict(model="NemoChonk-Nano-95B-A7B-Gyro-M-Fast",
                messages=[dict(role="user", content=prompt)],
                seed=42, max_tokens=limit, reasoning_effort="low")
    req = urllib.request.Request(f"http://{address}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=900) as response:
        data = json.load(response)
    elapsed = time.monotonic() - start
    tokens = data["usage"]["completion_tokens"]
    answer = data["choices"][0]["message"].get("content") or ""
    print(f"{label} {tokens} tokens in {elapsed:.2f}s ({tokens/elapsed:.2f} tok/s)", flush=True)
    print(answer, flush=True)
