#!/usr/bin/env python3
import json, subprocess, sys

gold, doc = sys.argv[1], sys.argv[2]

for rec in json.load(open(gold)):
    q = (rec.get("evidence") or {}).get("quote")
    print(q, len(q))
    if not q:
        continue
    r = subprocess.run(
        [sys.executable, "/lhome/ific/d/dancon/grant-extraction/scripts/find_span.py", doc, q],
        capture_output=True, text=True,
    )
    line = r.stdout.strip().splitlines()[0] if r.stdout.strip() else f"exit {r.returncode}"
    print(f"{rec['requirement_id']}\t{line}")