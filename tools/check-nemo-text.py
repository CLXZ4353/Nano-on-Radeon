"""Seeded server-default answer checks for comparing Nemo decode paths on the same weights."""
import argparse
import json
import os
import urllib.request

ADDRESS = os.getenv("NEMO_ADDR", "127.0.0.1:1234")
CASES = [
    ("Quanto fa 37 per 19?", "703"),
    ("What does Python print? print(sum(i*i for i in range(6)))", "55"),
    ("Traduci in inglese la parola 'finestra'.", "window"),
    ("Which city is the capital of Portugal?", "Lisbon"),
    ("Ada arrived before Bea. Cam arrived after Bea. Who was second?", "Bea"),
    ("Extract the value of b from this JSON: {\"a\":92,\"b\":17,\"c\":12}", "17"),
    ("A triangle has angles 43 and 76 degrees. Give the third angle in degrees.", "61"),
    ("Qual è il codice di Nora? Milo=FN62, Nora=AK93, Luca=BK39.", "AK93"),
]


def request(prompt, timeout=600, limit=512):
    body = dict(model="NemoChonk-Nano-95B-A7B-Gyro-M-Fast", seed=42,
                max_tokens=limit, reasoning_effort="low",
                messages=[dict(role="user", content=prompt)])
    req = urllib.request.Request(f"http://{ADDRESS}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def check(question, expected):
    data = request(question + " Answer with just the word or number.")
    answer = data["choices"][0]["message"].get("content") or ""
    ok = answer.strip().rstrip(".!").casefold() == expected.casefold()
    print(json.dumps(dict(question=question, expected=expected, answer=answer,
                          passed=ok, timings=data["timings"])), flush=True)
    return ok


def check_long():
    def ask(n, limit):
        prompt = ("Memorizza questi codici per la domanda alla fine. Il codice di Ada è 83419.\n"
                  + " blue" * (n // 2)
                  + "\nIl codice di Luca è 27153.\n" + " blue" * (n - n // 2)
                  + "\nIl codice di Maria è 62504. Rispondi con i codici di Ada, Luca e Maria "
                    "in quest'ordine, separati da spazi, senza altro testo.")
        return request(prompt, timeout=86400, limit=limit)

    a, b = [ask(n, 1)["usage"]["prompt_tokens"] for n in (32, 96)]
    if b - a != 64:
        raise SystemExit("Unexpected padding token count")
    result = ask(261632 - a + 32, 512)
    answer = result["choices"][0]["message"].get("content") or ""
    print(result["usage"], result["timings"], repr(answer), flush=True)
    return result["usage"]["prompt_tokens"] == 261632 and answer.strip() == "83419 27153 62504"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--long", action="store_true", help="Run the 261632-token retrieval check only")
    if parser.parse_args().long:
        if not check_long():
            raise SystemExit("Long retrieval failed")
    elif not all([check(*case) for case in CASES]):
        raise SystemExit("Check model responses")
