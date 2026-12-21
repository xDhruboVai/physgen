"""Check docs/test_ai/prompts.csv (task D1).

Usage: python tools/check_prompts.py [path]

Prints OK and exits 0 if the file follows the rules in docs/test_ai/README.md,
otherwise prints each problem and exits 1. Only the standard library is needed.
"""
import csv
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parent.parent / "docs" / "test_ai" / "prompts.csv"
ORDER = ["free_fall", "ramp_slide", "rolling", "billiards", "stack", "dominoes", "projectile_bin"]
COUNTS = {s: 14 for s in ORDER}
COUNTS["free_fall"] = 15
COUNTS["ramp_slide"] = 15
FORBIDDEN = ["impossible", "glitch", "magic", "wrong", "floating", "float", "hover", "levitate", "freeze",
             "frozen", "reverse", "backwards", "teleport", "vanish", "disappear", "suddenly", "mid-air stop",
             "slow motion", "strange", "weird", "surreal", "defy", "anomaly", "violation", "physics"]
MAX_LEN = 400


def check(path=DEFAULT):
    """Return a list of problem strings (empty list means the file is fine)."""
    problems = []
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or rows[0] != ["prompt_id", "scenario", "prompt"]:
        problems.append("header must be prompt_id,scenario,prompt")
    body = rows[1:]
    if len(body) != 100:
        problems.append("expected 100 rows, found %d" % len(body))
    counts = {}
    seen = {}
    for n, row in enumerate(body, start=1):
        if len(row) != 3:
            problems.append("row %d: expected 3 columns, found %d" % (n, len(row)))
            continue
        pid, scen, prompt = row
        if pid != str(n):
            problems.append("row %d: prompt_id is %r, expected %d" % (n, pid, n))
        if scen not in ORDER:
            problems.append("id %d: unknown scenario %r" % (n, scen))
        elif scen != ORDER[(n - 1) % 7]:
            problems.append("id %d: scenario %s breaks the interleaved order (expected %s)"
                            % (n, scen, ORDER[(n - 1) % 7]))
        counts[scen] = counts.get(scen, 0) + 1
        low = prompt.lower()
        if "static camera" not in low:
            problems.append("id %d: missing 'static camera'" % n)
        if "shadow" not in low:
            problems.append("id %d: missing 'shadow'" % n)
        for w in FORBIDDEN:
            if w in low:
                problems.append("id %d: forbidden word %r" % (n, w))
        if len(prompt) >= MAX_LEN:
            problems.append("id %d: prompt is %d characters, limit is under %d" % (n, len(prompt), MAX_LEN))
        if low in seen:
            problems.append("id %d: same prompt as id %d" % (n, seen[low]))
        seen.setdefault(low, n)
    for s in ORDER:
        if counts.get(s, 0) != COUNTS[s]:
            problems.append("scenario %s: %d rows, expected %d" % (s, counts.get(s, 0), COUNTS[s]))
    return problems


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    problems = check(path)
    if problems:
        for p in problems:
            print(p)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
