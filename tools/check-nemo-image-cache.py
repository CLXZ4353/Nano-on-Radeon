"""Run against an idle local Nemo server with vision and cached turns. Requires Pillow."""
import base64
import io
import json
import urllib.request
from PIL import Image


def picture(color):
    data = io.BytesIO()
    Image.new("RGB", (192, 192), color).save(data, "PNG")
    url = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    return dict(role="user", content=[dict(type="image_url", image_url=dict(url=url)),
                                      dict(type="text", text="What color is this picture? One word.")])


def ask(messages):
    body = dict(model="NemoChonk-Nano-95B-A7B-Gyro-M-Fast", messages=messages,
                reasoning_effort="low", temperature=0, seed=42, max_tokens=128)
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:1234/v1/chat/completions",
                                json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=180) as response:
        result = json.load(response)
    msg = result["choices"][0]["message"]
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    print(cached, "/", usage["prompt_tokens"], result.get("timings", {}).get("prompt_ms"), msg["content"], flush=True)
    return msg, cached


history = [dict(role="system", content="Ignore padding." + " test" * 1024),
           dict(role="user", content="Say OK.")]
reply, _ = ask(history)
history.append(reply)
red, added = ask(history + [picture("red")])
follow = dict(role="user", content="Repeat the color of the image. One word.")
again, reused = ask(history + [picture("red"), red, follow])
# Extend the previous conversation with identical tokens and a different
# same-size image. Neither the live state nor the checkpoint is valid.
replacement = history + [picture("blue"), red, follow, again, follow]
changed_answer, changed = ask(replacement)
blue, _ = ask(history + [picture("blue")])
cold, cold_count = ask(history + [picture("red"), red, follow])
assert cold_count == 0 and cold["content"] == again["content"]
replay, replay_count = ask(replacement)
assert replay_count == 0 and replay["content"] == changed_answer["content"]
assert "red" in red["content"].lower() and "red" in again["content"].lower()
assert "blue" in blue["content"].lower() and changed == 0
assert min(added, reused) >= 1024, "Lost prompt cache"
