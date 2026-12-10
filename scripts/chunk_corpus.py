#!/usr/bin/env python3
"""Inspect or write chunk boundaries for processed documents.

Usage:
    # inspect: print first/last of each chunk for one document
    python scripts/chunk_corpus.py data/processed/941264.json

    # write: build corpus.jsonl from several documents
    python scripts/chunk_corpus.py data/processed/941264.json data/processed/941269.json \
        data/processed/894743.json data/processed/942439.json \
        --write data/corpus/corpus.jsonl --stop-doc 941269 --stop-at 26142
"""
import argparse
import json
import re
import sys
from pathlib import Path

DEFAULT_MARKER = r"^(Artículo \d+|Base \d+|§\w+|\d+\.\s|\d+\.\-|[a-z]\)\s|[a-z]\.\s)"
DEFAULT_MARKER = r"^(Artículo \d+|Base \d+|§\w+|\d+\.|[a-z]\)|\d+\.\-)"
DEFAULT_MARKER = r"^(Artículo \d+|Base \d+|§\w+|\d+\.\d+\.|\d+\.\s|\d+\.\-|[a-z]\)\s|[a-z]\.\s)"

def find_boundaries(text: str, marker: re.Pattern) -> list[int]:
    boundaries = [0]
    for m in marker.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        if line_start > boundaries[-1]:
            boundaries.append(line_start)
    boundaries.append(len(text))
    return boundaries


def merge_small(chunks, min_chars=150):
    """Merge chunks shorter than min_chars into the next chunk (or previous, at the end)."""
    if not chunks:
        return chunks
    out = []
    pending = None
    for s, e in chunks:
        if pending is not None:
            s = pending
            pending = None
        if e - s < min_chars and out:
            # merge into previous
            ps, _ = out.pop()
            out.append((ps, e))
        elif e - s < min_chars:
            pending = s  # merge into next
        else:
            out.append((s, e))
    if pending is not None:
        # trailing small chunk: merge into previous
        ps, pe = out.pop()
        out.append((ps, len(chunks[-1]) and pe if False else pe))
    return out


def build_chunks(doc, marker, stop_doc=None, stop_at=None, min_chars=150):
    text = doc["text"]
    docid = doc["document_id"]
    if docid == stop_doc:
        text = text[:stop_at]
    boundaries = find_boundaries(text, marker)
    raw = list(zip(boundaries, boundaries[1:]))
    # merge tiny chunks
    merged = []
    for i, (s, e) in enumerate(raw):
        if e - s < min_chars and merged:
            ps, _ = merged.pop()
            merged.append((ps, e))
        else:
            merged.append((s, e))
    # if the first chunk is tiny, merge into the second
    if len(merged) > 1 and merged[0][1] - merged[0][0] < min_chars:
        s0, _ = merged[0]
        _, e1 = merged[1]
        merged = [(s0, e1)] + merged[2:]
    docid = doc["document_id"]
    out = []
    for i, (s, e) in enumerate(merged):
        out.append({
            "chunk_id": f"{docid}-{i:03d}",
            "document_id": docid,
            "span_start": s,
            "span_end": e,
            "text": text[s:e],
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("docs", type=Path, nargs="+")
    ap.add_argument("--stop-doc", type=str, nargs="?", default=None,
                    help="if set, stop processing this document at stop_at")
    ap.add_argument("--stop-at", type=int, nargs="?", default=None,
                    help="if set, stop processing this document at stop_at")
    ap.add_argument("--marker", default=DEFAULT_MARKER)
    ap.add_argument("--min-chars", type=int, default=150)
    ap.add_argument("--write", type=Path, default=None,
                    help="if set, write all chunks to this JSONL file")
    ap.add_argument("--preview", type=int, default=60,
                    help="chars to show at start/end of each chunk in inspect mode")
    args = ap.parse_args()

    marker = re.compile(args.marker, re.MULTILINE)
    all_chunks = []
    for path in args.docs:
        doc = json.loads(path.read_text(encoding="utf-8"))
        chunks = build_chunks(doc, marker, stop_doc=args.stop_doc, stop_at=args.stop_at, min_chars=args.min_chars)
        all_chunks.extend(chunks)
        if args.write is None:
            print(f"=== {doc['document_id']}: {len(chunks)} chunks ===")
            for c in chunks:
                t = c["text"]
                head = t[:args.preview].replace("\n", " ")
                tail = t[-args.preview:].replace("\n", " ") if len(t) > args.preview else ""
                print(f"[{c['chunk_id']}] {c['span_start']:6d}-{c['span_end']:6d} "
                      f"({len(t):5d})")
                print(f"    head: {head!r}")
                if tail:
                    print(f"    tail: {tail!r}")

    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        with args.write.open("w", encoding="utf-8") as f:
            for c in all_chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"wrote {len(all_chunks)} chunks to {args.write}", file=sys.stderr)


if __name__ == "__main__":
    main()