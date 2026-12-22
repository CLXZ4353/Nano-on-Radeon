"""Check two same-sized image inputs followed by a text-only request."""
import base64
import json
import os
import struct
import urllib.request
import zlib

address = os.getenv("NEMO_ADDR", "127.0.0.1:1234")


def swatch(rgb):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    header = struct.pack(">IIBBBBB", 224, 224, 8, 2, 0, 0, 0)
    pixels = (b"\0" + bytes(rgb)*224)*224
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(pixels)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode()


def check(rgb, expected):
    if rgb:
        prompt = [{"type": "image_url", "image_url": {"url": swatch(rgb)}},
                  {"type": "text", "text": "Name the color of this image in English. Answer in one word."}]
    else:
        prompt = "Respond with only the English word for the number after six."
    payload = dict(model="NemoChonk-Nano-95B-A7B-Gyro-M-Fast", seed=42,
                   reasoning_effort="low", max_tokens=384, messages=[dict(role="user", content=prompt)])
    req = urllib.request.Request(f"http://{address}/v1/chat/completions",
                                 json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    answer = result["choices"][0]["message"].get("content") or ""
    print(expected, repr(answer), result["usage"], flush=True)
    return expected in answer.lower().split() or answer.strip().lower().strip(".!") == expected


if __name__ == "__main__":
    if not all([check((255, 0, 0), "red"), check((0, 0, 255), "blue"), check(None, "seven")]):
        raise SystemExit("Check model responses")
