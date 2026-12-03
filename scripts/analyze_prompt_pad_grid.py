#!/usr/bin/env python3
"""Aggregate variant-A summaries across (prompt version, pad) configurations.

Usage:
    python scripts/analyze_prompt_pad_grid.py runs/variant_a
    python scripts/analyze_prompt_pad_grid.py runs/variant_a --csv

Expects:
    runs/variant_a/
      extract_v1/pad0/summary_941264.json
      extract_v1/pad0/summary_941269.json
      ...
      extract_v1/pad100/...
      extract_v1/pad200/...
      extract_v2/pad0/...
      extract_v2/pad100/...

Prints:
  1. grid: (prompt, pad) x (n, parsed, field accuracies), aggregate across docs
  2. per-document parsed/n for each (prompt, pad), so 941269's behaviour is visible
  3. the v2-vs-v1 deltas at each pad, and the 941269-specific delta
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = ["type", "subject", "comparator", "is_requirement", "epistemic_status", "value_loose"]


def load_grid(root: Path):
    """Return {(prompt_stem, pad, docid): summary}."""
    by_key = {}
    prompts, pads, docs = set(), set(), set()
    for prompt_dir in sorted(root.iterdir()):
        if not prompt_dir.is_dir():
            continue
        if not prompt_dir.name.startswith("extract_"):
            continue
        prompt = prompt_dir.name
        for pad_dir in sorted(prompt_dir.glob("pad*")):
            try:
                pad = int(pad_dir.name[3:])
            except ValueError:
                continue
            for f in sorted(pad_dir.glob("summary_*.json")):
                docid = f.stem[len("summary_"):]
                s = json.loads(f.read_text(encoding="utf-8"))
                by_key[(prompt, pad, docid)] = s
                prompts.add(prompt)
                pads.add(pad)
                docs.add(docid)
    return by_key, sorted(prompts), sorted(pads), sorted(docs)


def aggregate(by_key, prompt, pad):
    keys = [k for k in by_key if k[0] == prompt and k[1] == pad]
    if not keys:
        return None
    out = {"n": 0, "parsed": 0, **{f: 0 for f in FIELDS}}
    for k in keys:
        s = by_key[k]
        out["n"] += s["n_records"]
        out["parsed"] += s["n_parse_ok"]
        for f in FIELDS:
            out[f] += s["field_accuracy"].get(f, [0, 0])[0]
    return out


def fmt(n, d):
    return f"{n:3d}/{d:<3d}" if d else "  -  "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()

    by_key, prompts, pads, docs = load_grid(args.root)
    if not prompts or not pads:
        print(f"no (prompt, pad) summaries found under {args.root}", file=sys.stderr)
        sys.exit(1)

    print(f"root: {args.root}")
    print(f"prompts: {prompts}")
    print(f"pads:    {pads}")
    print(f"docs:    {docs}")
    print()

    # ---- 1. grid aggregate ----
    header = f"{'prompt':>12} {'pad':>4}  {'n':>3}  {'parsed':>8}  " + \
             "  ".join(f"{f:>18}" for f in FIELDS)
    if args.csv:
        cols = ["prompt", "pad", "n", "parsed"] + FIELDS
        print(",".join(cols))
        for prompt in prompts:
            for pad in pads:
                a = aggregate(by_key, prompt, pad)
                if a is None:
                    continue
                row = [prompt, pad, a["n"], a["parsed"]] + [a[f] for f in FIELDS]
                print(",".join(str(x) for x in row))
        return

    print("== aggregate, by (prompt, pad) ==")
    print(header)
    print("-" * len(header))
    for prompt in prompts:
        for pad in pads:
            a = aggregate(by_key, prompt, pad)
            if a is None:
                continue
            row = [
                f"{prompt:>12}",
                f"{pad:>4}",
                f"{a['n']:>3}",
                fmt(a["parsed"], a["n"]),
            ] + [fmt(a[f], a["n"]) for f in FIELDS]
            print("  ".join(row))

    # ---- 2. per-document parsed/n ----
    print()
    print("== parsed/n, by document ==")
    for prompt in prompts:
        for pad in pads:
            cells = []
            any_doc = False
            for docid in docs:
                s = by_key.get((prompt, pad, docid))
                if s is None:
                    cells.append("   -  ")
                else:
                    any_doc = True
                    cells.append(fmt(s["n_parse_ok"], s["n_records"]))
            if not any_doc:
                continue
            print(f"{prompt:>12} pad={pad:<4}  " + "  ".join(f"{c:>8}" for c in cells)
                  + "   " + "  ".join(f"{d:>10}" for d in docs))

    # ---- 3. v2-vs-v1 delta at each pad ----
    if "extract_v1" in prompts and "extract_v2" in prompts:
        print()
        print("== v2 - v1 delta (positive = v2 better), by pad ==")
        print(f"{'pad':>4}  " + "  ".join(f"{f:>18}" for f in FIELDS))
        for pad in pads:
            v1 = aggregate(by_key, "extract_v1", pad)
            v2 = aggregate(by_key, "extract_v2", pad)
            if not v1 or not v2:
                continue
            row = []
            for f in FIELDS:
                delta = v2[f] - v1[f]
                row.append(f"{delta:+d}/{v1['n']:<3}")
            print(f"{pad:>4}  " + "  ".join(f"{r:>18}" for r in row))

        # 941269-specific delta, since that's the type-generalization test
        print()
        print("== v2 - v1 delta for 941269 (type-generalization test) ==")
        for pad in pads:
            v1 = by_key.get(("extract_v1", pad, "941269"))
            v2 = by_key.get(("extract_v2", pad, "941269"))
            if not v1 or not v2:
                continue
            parsed_delta = v2["n_parse_ok"] - v1["n_parse_ok"]
            print(f"  pad={pad:>3}  parsed {v1['n_parse_ok']}/{v1['n_records']} -> "
                  f"{v2['n_parse_ok']}/{v2['n_records']}  (delta {parsed_delta:+d})")
            for f in FIELDS:
                a = v1["field_accuracy"].get(f, [0, 0])[0]
                b = v2["field_accuracy"].get(f, [0, 0])[0]
                if a != b:
                    print(f"           {f}: {a} -> {b}  (delta {b-a:+d})")

    print()
    print("note: n≈45; a 1–2 record delta is within noise, ≥5 is worth reading.")
    print("      the 941269 block is the type-generalization test: v1's nulls on")
    print("      non-document records should flip to parsed under v2 if the")
    print("      hypothesis (second example teaches the type) holds.")


if __name__ == "__main__":
    main()