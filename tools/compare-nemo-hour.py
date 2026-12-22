"""Compare two BenchMix Hour run prefixes ending in -173 and -811."""
import argparse
import json
from pathlib import Path


def load(prefix, seed):
    folder = Path(f"{prefix}-{seed}")
    manifest = json.loads((folder / "manifest.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    rows = [json.loads(line) for line in (folder / "results.jsonl").read_text().splitlines()]
    if not (summary["complete"] and manifest["plan"]["seed"] == seed
            and len(rows) == len({row["id"] for row in rows}) == manifest["n"] == 17
            and summary["overall"]["errors"] == 0):
        raise ValueError(f"Incomplete or invalid panel in {folder}")
    return manifest["plan"], rows


def metrics(rows):
    def speed(items):
        return round(1000 * sum(r["decode_n"] for r in items) / sum(r["decode_ms"] for r in items), 2)
    return dict(n=len(rows), passed=sum(r["ok"] for r in rows),
                truncated=sum(r["truncated"] for r in rows), empty=sum(r["empty"] for r in rows),
                tokens=sum(r["tokens"] for r in rows), wall_s=round(sum(r["wall"] for r in rows), 2),
                decode_tps=speed(rows), decode_tps_without_first=speed(rows[1:]))


def compare(left, right):
    report = {}
    a, b = [], []
    for seed in (173, 811):
        plan, x = load(left, seed)
        other, y = load(right, seed)
        if plan != other or any((r["id"], r["request_hash"]) != (s["id"], s["request_hash"])
                                for r, s in zip(x, y)):
            raise ValueError(f"Different plans or requests for seed {seed}")
        a.extend(x)
        b.extend(y)
        report[seed] = dict(left=metrics(x), right=metrics(y),
                            gained=[r["id"] for r, s in zip(x, y) if s["ok"] and not r["ok"]],
                            lost=[r["id"] for r, s in zip(x, y) if r["ok"] and not s["ok"]],
                            changed_outputs=[r["id"] for r, s in zip(x, y) if any(
                                r[k] != s[k] for k in ("content", "finish", "tokens", "reasoning_chars"))])
    report["all"] = dict(left=metrics(a), right=metrics(b))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    args = parser.parse_args()
    print(json.dumps(compare(args.left, args.right), indent=2))
