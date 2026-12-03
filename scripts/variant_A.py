#!/usr/bin/env python3
"""Variant A runner: prompt-only extraction over a gold file.

Usage:
    python run_variant_a.py data/gold/941264_gold.json
    python run_variant_a.py data/gold/941264_gold.json --out runs/variant_a

For each record with is_requirement=true:
  - take the passage around evidence.span_start from the processed doc
  - assemble the fixed prompt from prompts/
  - run the model
  - parse and compare to the gold record
  - save a per-record JSON and append to a summary
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "/lhome/ific/d/dancon/LLModels/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
PROCESSED_DIR = Path("/lhome/ific/d/dancon/grant-extraction/data/processed")
RUNS_DIR = Path("/lhome/ific/d/dancon/grant-extraction/runs")
PROMPTS_DIR = Path("/lhome/ific/d/dancon/grant-extraction/prompts")

PASSAGE_PAD = 0  # chars on each side of the evidence span

PROMPT_EXAMPLES = {
    "extract_v1.txt": {
        "{EXAMPLE_JSON}": "example_document.json",
    },
    "extract_v2.txt": {
        "{EXAMPLE_DOCUMENT}": "example_document.json",
        "{EXAMPLE_BOOLEAN}": "example_boolean.json",
    },
}


def load_prompt(template_name: str):
    system = (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()
    template = (PROMPTS_DIR / template_name).read_text(encoding="utf-8")
    if template_name not in PROMPT_EXAMPLES:
        raise ValueError(
            f"no example mapping for {template_name!r}; "
            f"add it to PROMPT_EXAMPLES"
        )
    for placeholder, fname in PROMPT_EXAMPLES[template_name].items():
        content = (PROMPTS_DIR / fname).read_text(encoding="utf-8").strip()
        template = template.replace(placeholder, content)
    return system, template


def build_passage(doc, record, pad=PASSAGE_PAD):
    """Return a text window around the record's evidence span."""
    ev = record.get("evidence") or {}
    s = ev.get("span_start")
    e = ev.get("span_end")
    if s is None or e is None:
        return None
    lo = max(0, s - pad)
    hi = min(len(doc["text"]), e + pad)
    return doc["text"][lo:hi]


def parse_model_output(raw):
    """Strip markdown fences if any, then json.loads."""
    t = raw.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.endswith("```"):
            t = t[: -len("```")].rstrip()
    return json.loads(t)


def score_record(pred, gold):
    """Field-level comparison. Returns a dict of booleans per checked field."""
    def eq(field):
        return pred.get(field) == gold.get(field)

    def value_match():
        pv = pred.get("value")
        gv = gold.get("value")
        if pv is None and gv is None:
            return True
        if isinstance(gv, list) and isinstance(pv, list):
            return len(set(pv) & set(gv)) > 0
        return pv == gv

    return {
        "type": eq("type"),
        "subject": eq("subject"),
        "comparator": eq("comparator"),
        "is_requirement": eq("is_requirement"),
        "epistemic_status": eq("epistemic_status"),
        "value_loose": value_match(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", type=Path, help="a gold JSON file (list of records)")
    ap.add_argument("--out", type=Path, default=None,
                help="output dir (default: runs/variant_a/pad{pad})")
    ap.add_argument("--prompt-version", default="extract_v1.txt",
                    help="prompt file under prompts/ to use")
    ap.add_argument("--pad", type=int, default=100, help="chars on each side of the evidence span")
    args = ap.parse_args()

    prompt_version = args.prompt_version
    if args.out is None:
        prompt_stem = Path(prompt_version).stem  # "extract_v1"
        args.out = RUNS_DIR / "variant_a" / prompt_stem / f"pad{args.pad}"
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    system, user_template = load_prompt(prompt_version)

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    if not gold:
        print("empty gold file")
        return
    doc_id = gold[0]["evidence"]["document_id"]
    doc = json.loads((PROCESSED_DIR / f"{doc_id}.json").read_text(encoding="utf-8"))

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, revision=REVISION, device_map="auto", dtype=dtype,
    )
    print(f"device: {model.device}, dtype: {model.dtype}")

    results = []
    for rec in gold:
        rid = rec["requirement_id"]
        if not rec.get("is_requirement", True):
            print(f"[skip] {rid}: not a requirement")
            continue
        passage = build_passage(doc, rec, pad=args.pad)
        if passage is None:
            print(f"[skip] {rid}: no span")
            continue

        user_content = user_template.replace("{passage}", passage)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(model.device)

        t0 = time.time()
        outputs = model.generate(
            **inputs, max_new_tokens=1024, do_sample=False,
            temperature=None, top_p=None, top_k=None,
        )
        elapsed = time.time() - t0

        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
        try:
            pred = parse_model_output(raw)
            parse_ok = isinstance(pred, dict) and pred  # must be a non-empty dict
        except json.JSONDecodeError as e:
            pred = {"_parse_error": str(e), "_raw": raw}
            parse_ok = False

        scores = score_record(pred, rec) if parse_ok else {}
        result = {
            "requirement_id": rid,
            "passage": passage,
            "input_tokens": int(inputs["input_ids"].shape[-1]),
            "generated_tokens": int(generated_ids.shape[-1]),
            "elapsed_seconds": elapsed,
            "raw_output": raw,
            "parse_ok": parse_ok,
            "pred": pred,
            "gold": rec,
            "scores": scores,
        }
        results.append(result)

        record_path = out_dir / f"{rid}.json"
        record_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(f"[{rid}] parse_ok={parse_ok} scores={scores}")

    summary = {
        "gold_file": str(args.gold),
        "prompt_version": prompt_version,
        "pad": args.pad,
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "revision": REVISION,
        "dtype": str(dtype),
        "n_records": len(results),
        "n_parse_ok": sum(1 for r in results if r["parse_ok"]),
        "field_accuracy": {},
        "total_input_tokens": sum(r["input_tokens"] for r in results),
        "total_generated_tokens": sum(r["generated_tokens"] for r in results),
        "total_elapsed_seconds": sum(r["elapsed_seconds"] for r in results),
    }
    for field in ("type", "subject", "comparator", "is_requirement", "epistemic_status", "value_loose"):
        correct = sum(1 for r in results if r.get("scores", {}).get(field) is True)
        summary["field_accuracy"][field] = (correct, len(results))

    summary_path = out_dir / f"summary_{args.gold.stem}.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nsaved {len(results)} records and summary to {out_dir}")
    print(json.dumps(summary["field_accuracy"], indent=2))


if __name__ == "__main__":
    main()