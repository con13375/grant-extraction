#!/usr/bin/env python3
"""Sync evidence.quote in a gold JSON to the exact text[span_start:span_end].

Usage:
    python scripts/sync_quotes.py data/gold/941264.json data/processed/941264.json \
        data/gold/941264_corrected.json

    # overwrite in place
    python scripts/sync_quotes.py data/gold/941264.json data/processed/941264.json --in-place

For each record:
  - if evidence.span_start and evidence.span_end are set, quote := text[s:e]
  - if the existing quote differs from the slice *only* by whitespace,
    it is silently replaced (expected)
  - if it differs in non-whitespace content, it is replaced but flagged,
    so you can review the record by hand
  - records with no spans are copied unchanged and flagged
  - records whose span is out of bounds are skipped and flagged
Exit 0 if no content-level mismatches; exit 1 if any were flagged.
"""
import argparse
import json
import re
import sys
from pathlib import Path


def ws_normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", type=Path, help="input gold JSON (list of records)")
    ap.add_argument("doc", type=Path, help="processed document JSON with 'text'")
    ap.add_argument("out", type=Path, nargs="?", default=None,
                    help="output path (default: alongside input as <stem>_corrected.json)")
    ap.add_argument("--in-place", action="store_true",
                    help="overwrite the input file instead of writing <stem>_corrected.json")
    args = ap.parse_args()

    doc = json.loads(args.doc.read_text(encoding="utf-8"))
    text = doc["text"]
    text_len = len(text)

    if "num_chars" in doc and doc["num_chars"] != text_len:
        print(f"WARN: num_chars={doc['num_chars']} != len(text)={text_len}", file=sys.stderr)

    records = json.loads(args.gold.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        print(f"ERROR: {args.gold} top-level JSON is not a list", file=sys.stderr)
        sys.exit(1)

    content_mismatches = []
    missing_spans = []
    out_of_bounds = []

    for rec in records:
        rid = rec.get("requirement_id", "<no id>")
        ev = rec.get("evidence") or {}
        s, e = ev.get("span_start"), ev.get("span_end")

        if s is None or e is None:
            missing_spans.append(rid)
            continue
        if not (0 <= s <= e <= text_len):
            out_of_bounds.append((rid, s, e, text_len))
            continue

        new_quote = text[s:e]
        old_quote = ev.get("quote")

        if old_quote is not None and ws_normalize(old_quote) != ws_normalize(new_quote):
            # non-whitespace content differs -- real change worth flagging
            content_mismatches.append((rid, old_quote, new_quote))
        ev["quote"] = new_quote
        rec["evidence"] = ev

    if args.in_place:
        out_path = args.gold
    elif args.out is not None:
        out_path = args.out
    else:
        out_path = args.gold.with_name(args.gold.stem + "_corrected.json")

    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_path}  ({len(records)} records)")

    if missing_spans:
        print(f"\nrecords without spans (quote left unchanged): {len(missing_spans)}")
        for rid in missing_spans:
            print(f"  {rid}")
    if out_of_bounds:
        print(f"\nspan out of bounds (skipped): {len(out_of_bounds)}")
        for rid, s, e, n in out_of_bounds:
            print(f"  {rid}: span {s}-{e}, text length {n}")
    if content_mismatches:
        print(f"\ncontent-level mismatches (quote replaced, please review): {len(content_mismatches)}")
        for rid, old, new in content_mismatches:
            print(f"  {rid}:")
            print(f"    was: {old[:120]!r}{'...' if len(old) > 120 else ''}")
            print(f"    now: {new[:120]!r}{'...' if len(new) > 120 else ''}")

    if content_mismatches or out_of_bounds:
        sys.exit(1)


if __name__ == "__main__":
    main()