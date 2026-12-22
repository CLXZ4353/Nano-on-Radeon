"""Measure exact-prefix reuse and cold replies on an isolated Nemo server."""
import argparse
import copy
import json
import os
import urllib.request

ADDRESS = os.getenv("NEMO_ADDR", "127.0.0.1:1234")
TOOLS = [dict(type="function", function=dict(name="lookup_ticket",
         description="Return a ticket status by numeric id.",
         parameters=dict(type="object", properties={"id": {"type": "integer"}}, required=["id"])))]


def turn(history, choice, label):
    body = dict(model="NemoChonk-Nano-95B-A7B-Gyro-M-Fast", messages=history,
                tools=TOOLS, tool_choice=choice, seed=42, temperature=0,
                reasoning_effort="low", max_tokens=384)
    request = urllib.request.Request(f"http://{ADDRESS}/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        result = json.load(response)
    msg = result["choices"][0]["message"]
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    print(json.dumps(dict(label=label, prompt=usage["prompt_tokens"], cached=cached,
                          fresh=usage["prompt_tokens"] - cached, completion=usage["completion_tokens"],
                          prefill_ms=round(result["timings"]["prompt_ms"], 2), answer=msg.get("content"),
                          calls=msg.get("tool_calls"))), flush=True)
    history.append(msg)
    return cached, msg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--padding", type=int, default=2048)
    parser.add_argument("--omit-reasoning", action="store_true")
    args = parser.parse_args()
    history = [dict(role="system", content="Use the provided tool when asked. Treat the following as padding."
                    + " blue" * args.padding), dict(role="user", content="Look up ticket 42. Reply with its status only.")]
    cold, msg = turn(history, "required", "call")
    call, = msg["tool_calls"]
    fn = call["function"]
    if fn["name"] != "lookup_ticket" or json.loads(fn["arguments"]) != {"id": 42}:
        raise SystemExit("Unexpected tool call")
    if args.omit_reasoning and not msg.pop("reasoning_content", None):
        raise SystemExit("Missing reasoning to omit")
    history.append(dict(role="tool", tool_call_id=call["id"], content='{"status":"approved"}'))
    tool_history = copy.deepcopy(history)
    tool, answer = turn(history, "auto", "result")
    history.append(dict(role="user", content="What ticket number did we just check? Reply with the number only."))
    follow_history = copy.deepcopy(history)
    follow, number = turn(history, "auto", "follow")
    history[0]["content"] = "New session. " + history[0]["content"]
    history.append(dict(role="user", content="Reply with the number 7."))
    reset, control = turn(history, "auto", "changed-prefix")
    # Replay in reverse order so neither request extends the active cache.
    nc, cold_number = turn(follow_history, "auto", "cold-follow")
    ac, cold_answer = turn(tool_history, "auto", "cold-result")
    if "approved" not in (answer.get("content") or "").lower() or "42" not in (number.get("content") or "") or "7" not in (control.get("content") or ""):
        raise SystemExit("Unexpected answer")
    if any(x.get("content") != y.get("content") or x.get("tool_calls") or y.get("tool_calls")
           for x, y in ((cold_answer, answer), (cold_number, number))):
        raise SystemExit("Cached and cold answers differ")
    if cold or reset or nc or ac or min(tool, follow) < args.padding:
        raise SystemExit("Prefix reuse check failed")


if __name__ == "__main__":
    main()
