"""Measure Linux server storage reads around an isolated foreground test."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def counters(pid):
    proc = Path("/proc") / str(pid)
    stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    io = dict(line.split(": ") for line in (proc / "io").read_text().splitlines())
    return stat[19], int(io["read_bytes"]), int(stat[9])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command:
        parser.error("Provide a client command after the server PID")
    start, reads, faults = counters(args.pid)
    result = subprocess.run(args.command)
    end, after, major = counters(args.pid)
    if start != end:
        raise SystemExit("Server PID was reused")
    print(json.dumps(dict(server_pid=args.pid, read_bytes=after - reads,
                          major_faults=major - faults, client_status=result.returncode)))
    return result.returncode or int(after != reads or major != faults)


if __name__ == "__main__":
    sys.exit(main())
