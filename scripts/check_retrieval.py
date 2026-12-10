#!/usr/bin/env python3
"""Check whether the retrieved chunk contains the gold evidence span.

Usage:
    python scripts/check_retrieval.py runs/variant_b/extract_v2/k1
    python scripts/check_retrieval.py runs/variant_b/extract_v2/k1 --a runs/variant_a/extract_v2/pad0

For each per-record JSON in the B run directory:
  - compare retrieved[0]'s (span_start, span_end) to gold.evidence's
  - report: FOUND (evidence inside the retrieved chunk), MISSED (not),
    or NO_EVIDENCE (gold record has no span)
  - if --a is given, also load the corresponding A record and report
    whether A and B scored the same fields, so the "B is worse" cases
    are visible alongside "retrieval missed"
"""
import argparse
import json
from pathlib import Path

FIELDS = ["type", "subject", "comparator", "is_requirement", "epistemic_status", "value_loose"]


def load_a_records(a_dir):
    out = {}
    if a_dir is None:
        return out
    for p in sorted(a_dir.glob("*.json")):
        if p.name.startswith("summary_"):
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        out[rec["requirement_id"]] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("b_dir", type=Path)
    ap.add_argument("--a", type=Path, default=None,
                    help="optional variant-A run dir, to compare scores")
    args = ap.parse_args()

    a_by_id = load_a_records(args.a)
    rows = []
    for p in sorted(args.b_dir.glob("*.json")):
        if p.name.startswith("summary_"):
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        rid = rec["requirement_id"]
        gold_ev = (rec.get("gold") or {}).get("evidence") or {}
        gs, ge = gold_ev.get("span_start"), gold_ev.get("span_end")
        retrieved = rec.get("retrieved") or []

        if gs is None or not retrieved:
            status = "NO_EVIDENCE" if gs is None else "NO_RETRIEVED"
            top = None
        else:
            top = retrieved[0]
            status = "FOUND" if (top["span_start"] <= gs and ge <= top["span_end"]) else "MISSED"

        a = a_by_id.get(rid)
        delta = ""
        if a and rec.get("scores"):
            diffs = [f for f in FIELDS
                     if a.get("scores", {}).get(f) != rec["scores"].get(f)]
            if diffs:
                delta = "A->B: " + ",".join(
                    f"{f}:{a['scores'].get(f)}->{rec['scores'].get(f)}" for f in diffs
                )
            else:
                delta = "(same as A)"

        rows.append({
            "id": rid,
            "status": status,
            "chunk": top["chunk_id"] if top else "-",
            "retrieved_span": f"{top['span_start']}-{top['span_end']}" if top else "-",
            "gold_span": f"{gs}-{ge}" if gs is not None else "-",
            "delta": delta,
        })

    # print table
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    header = "  ".join(k.ljust(widths[k]) for k in rows[0])
    print(header)
    print("  ".join("-" * widths[k] for k in rows[0]))
    for r in rows:
        print("  ".join(str(r[k]).ljust(widths[k]) for k in rows[0]))

    # summary
    n = len(rows)
    found = sum(1 for r in rows if r["status"] == "FOUND")
    missed = sum(1 for r in rows if r["status"] == "MISSED")
    print()
    print(f"records: {n}   FOUND: {found}   MISSED: {missed}   other: {n - found - missed}")

    # cross-tab: when retrieval missed, was B worse than A?
    if a_by_id:
        missed_and_worse = sum(
            1 for r in rows
            if r["status"] == "MISSED" and r["delta"] and "A->B:" in r["delta"]
        )
        found_and_worse = sum(
            1 for r in rows
            if r["status"] == "FOUND" and r["delta"] and "A->B:" in r["delta"]
        )
        print()
        print(f"of the {missed} MISSED, {missed_and_worse} had a B-vs-A score change")
        print(f"of the {found} FOUND,  {found_and_worse} had a B-vs-A score change")
        print("(the 'FOUND and worse' cases are the model doing worse on the right chunk;")
        print(" the 'MISSED' cases are retrieval returning the wrong chunk.)")


if __name__ == "__main__":
    main()