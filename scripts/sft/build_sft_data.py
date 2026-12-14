#!/usr/bin/env python3
"""Build (prompt, completion) pairs from the gold set for SFT.

Usage:
    python scripts/sft/build_sft_data.py \
        --gold data/gold --processed data/processed \
        --out data/sft

Outputs:
    data/sft/train.jsonl
    data/sft/test.jsonl
    data/sft/build_manifest.json

Split is by document: --test-doc (default 942439) is the hold-out,
the other three are training. This is the "never split records from
the same document" rule from the plan.
"""
import argparse
import json
import re
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"


def load_prompt(template_name, prompt_examples):
    system = (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()
    template = (PROMPTS_DIR / template_name).read_text(encoding="utf-8")
    for placeholder, fname in prompt_examples[template_name].items():
        content = (PROMPTS_DIR / fname).read_text(encoding="utf-8").strip()
        template = template.replace(placeholder, content)
    return system, template


def build_passage(doc, record, pad=0):
    ev = record.get("evidence") or {}
    s, e = ev.get("span_start"), ev.get("span_end")
    if s is None or e is None:
        return None
    lo = max(0, s - pad)
    hi = min(len(doc["text"]), e + pad)
    return doc["text"][lo:hi]


def format_completion(record):
    """The gold record minus fields the prompt says not to emit.

    Also drops `requirement_id` (an identifier the evaluator assigns, not a
    prediction target) and strips the leading `{` from the serialized JSON so
    the completion continues from the prompt's trailing `## JSON\\n{` rather
    than emitting a second `{` (which would produce `{{...}}` at inference).
    """
    drop = {"evidence", "notes", "task", "requirement_id"}
    obj = {k: v for k, v in record.items() if k not in drop}
    return obj


def serialize_completion(obj):
    """Serialize the completion without its leading brace."""
    s = json.dumps(obj, ensure_ascii=False)
    if s.startswith("{"):
        s = s[1:]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--test-doc", default="942439",
                    help="document_id to use as the held-out test set")
    ap.add_argument("--prompt-version", default="extract_v3.txt")
    args = ap.parse_args()

    prompt_examples = {
        "extract_v3.txt": {
            "{EXAMPLE_DOCUMENT}": "example_document.json",
            "{EXAMPLE_BOOLEAN}": "example_boolean.json",
        },
    }
    system, template = load_prompt(args.prompt_version, prompt_examples)

    args.out.mkdir(parents=True, exist_ok=True)

    # cache processed docs by document_id
    docs = {}
    train_pairs, test_pairs = [], []

    for gold_path in sorted(args.gold.glob("*.json")):
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        for rec in gold:
            if not rec.get("is_requirement", True):
                continue
            ev = rec.get("evidence") or {}
            docid = ev.get("document_id")
            if docid is None:
                continue
            if docid not in docs:
                docs[docid] = json.loads(
                    (args.processed / f"{docid}.json").read_text(encoding="utf-8")
                )
            passage = build_passage(docs[docid], rec, pad=0)
            if passage is None:
                continue
            prompt = template.replace("{passage}", passage)
            completion = format_completion(rec)
            pair = {
                "prompt": prompt,
                "completion": serialize_completion(completion),
                "document_id": docid,
                "requirement_id": rec["requirement_id"],
            }
            if docid == args.test_doc:
                test_pairs.append(pair)
            else:
                train_pairs.append(pair)

    def write_jsonl(path, pairs):
        with path.open("w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    write_jsonl(args.out / "train.jsonl", train_pairs)
    write_jsonl(args.out / "test.jsonl", test_pairs)

    manifest = {
        "prompt_version": args.prompt_version,
        "system": system,
        "test_doc": args.test_doc,
        "n_train": len(train_pairs),
        "n_test": len(test_pairs),
        "train_docs": sorted({p["document_id"] for p in train_pairs}),
        "test_docs": sorted({p["document_id"] for p in test_pairs}),
        "completion_fields_dropped": ["evidence", "notes", "task"],
        "passage_pad": 0,
    }
    (args.out / "build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()