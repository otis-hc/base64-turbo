#!/usr/bin/env python3
"""Strip raw `cargo bench` output down to each benchmark's name, time and throughput.

Usage: cargo bench | benches/scripts/clean_bench.py > benches/results/<machine>-latest.txt
"""
import re
import sys

NAME_RE = re.compile(r"([A-Za-z0-9_]+_Performances/[^\s:]+)")
TIME_RE = re.compile(r"time:\s*\[.*?\]")
THRPT_RE = re.compile(r"thrpt:\s*\[.*?\]")


def clean(text):
    out = []
    current = None
    # A "change:" block holds deltas against the previous run, not measurements.
    in_change = False

    for line in map(str.strip, text.splitlines()):
        if not line:
            continue

        name = NAME_RE.search(line)
        if name and name.group(1) != current:
            current = name.group(1)
            if out:
                out.append("")
            out.append(f"Benchmarking {current}")
            in_change = False

        if line == "change:":
            in_change = True
        if in_change:
            continue

        for pattern in (TIME_RE, THRPT_RE):
            m = pattern.search(line)
            if m:
                out.append(f"  {m.group(0)}")

    return "\n".join(out)


if __name__ == "__main__":
    text = sys.stdin.read()
    if not text.strip():
        sys.exit("No input on stdin.")
    print(clean(text))
