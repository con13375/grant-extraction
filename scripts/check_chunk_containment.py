# scripts/check_chunk_containment.py
import json
from pathlib import Path

gold_dir = Path("data/gold")
corpus = [json.loads(l) for l in Path("data/corpus/corpus.jsonl").read_text().splitlines()]

# group chunks by document
by_doc = {}
for c in corpus:
    by_doc.setdefault(c["document_id"], []).append(c)

for gpath in sorted(gold_dir.glob("*.json")):
    for rec in json.loads(gpath.read_text(encoding="utf-8")):
        if not rec.get("is_requirement", True):
            continue
        ev = rec.get("evidence") or {}
        s, e = ev.get("span_start"), ev.get("span_end")
        if s is None:
            continue
        docid = ev["document_id"]
        hits = [c for c in by_doc.get(docid, []) if c["span_start"] <= s and e <= c["span_end"]]
        status = "OK" if len(hits) == 1 else ("SPLIT" if len(hits) == 0 else f"MULTI({len(hits)})")
        print(f"{rec['requirement_id']:14s} {status}")