#!/usr/bin/env python3
"""Variant C evaluation: run the fine-tuned adapter over a gold file.

Same per-record loop as variant_A.py (gold-span passage, extract_v2/extract_v3 prompt,
same scoring), but the model is the base Qwen 2.5 7B + the LoRA adapter
trained in variant C.

Usage:
    python variant_C_eval.py data/gold/942439.json \
        --adapter /lhome/.../runs/variant_c/lora-adapter \
        --out /lhome/.../runs/variant_c/eval
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "/lhome/ific/d/dancon/LLModels/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
PROCESSED_DIR = Path("/lhome/ific/d/dancon/grant-extraction/data/processed")
RUNS_DIR = Path("/lhome/ific/d/dancon/grant-extraction/runs")
PROMPTS_DIR = Path("/lhome/ific/d/dancon/grant-extraction/prompts")

PASSAGE_PAD = 0  # same as the A baseline (extract_v2/pad0)

PROMPT_EXAMPLES = {
    "extract_v3.txt": {
        "{EXAMPLE_DOCUMENT}": "example_document.json",
        "{EXAMPLE_BOOLEAN}": "example_boolean.json",
    },
}


def load_prompt(template_name):
    system = (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()
    template = (PROMPTS_DIR / template_name).read_text(encoding="utf-8")
    if template_name not in PROMPT_EXAMPLES:
        raise ValueError(f"no example mapping for {template_name!r}")
    for placeholder, fname in PROMPT_EXAMPLES[template_name].items():
        content = (PROMPTS_DIR / fname).read_text(encoding="utf-8").strip()
        template = template.replace(placeholder, content)
    return system, template


def build_passage(doc, record, pad=PASSAGE_PAD):
    ev = record.get("evidence") or {}
    s, e = ev.get("span_start"), ev.get("span_end")
    if s is None or e is None:
        return None
    return doc["text"][max(0, s - pad):min(len(doc["text"]), e + pad)]


def parse_model_output(raw):
    t = raw.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.endswith("```"):
            t = t[: -len("```")].rstrip()
    return json.loads(t)


def score_record(pred, gold):
    def eq(field):
        return pred.get(field) == gold.get(field)
    def value_match():
        pv, gv = pred.get("value"), gold.get("value")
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
    ap.add_argument("gold", type=Path)
    ap.add_argument("--adapter", type=Path, required=True,
                    help="path to the saved LoRA adapter directory")
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "variant_c" / "eval")
    ap.add_argument("--prompt-version", default="extract_v3.txt")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    system, user_template = load_prompt(args.prompt_version)

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    if not gold:
        return
    doc_id = gold[0]["evidence"]["document_id"]
    doc = json.loads((PROCESSED_DIR / f"{doc_id}.json").read_text(encoding="utf-8"))

    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, revision=REVISION, device_map="auto", dtype=dtype,
    )
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model.eval()
    print(f"device: {model.device}, dtype: {model.dtype}, adapter: {args.adapter}")

    results = []
    for rec in gold:
        rid = rec["requirement_id"]
        if not rec.get("is_requirement", True):
            print(f"[skip] {rid}: not a requirement")
            continue
        passage = build_passage(doc, rec)
        if passage is None:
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
        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=1024, do_sample=False,
                temperature=None, top_p=None, top_k=None,
            )
        elapsed = time.time() - t0

        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
        try:
            pred = parse_model_output(raw)
            parse_ok = isinstance(pred, dict) and bool(pred)
        except json.JSONDecodeError as e:
            pred = {"_parse_error": str(e), "_raw": raw}
            parse_ok = False

        scores = score_record(pred, rec) if parse_ok else {}
        results.append({
            "requirement_id": rid,
            "passage": passage,
            "raw_output": raw,
            "parse_ok": parse_ok,
            "pred": pred,
            "gold": rec,
            "scores": scores,
        })
        (args.out / f"{rid}.json").write_text(
            json.dumps(results[-1], ensure_ascii=False, indent=2)
        )
        print(f"[{rid}] parse_ok={parse_ok} scores={scores}")

    summary = {
        "gold_file": str(args.gold),
        "prompt_version": args.prompt_version,
        "adapter": str(args.adapter),
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "revision": REVISION,
        "dtype": str(dtype),
        "n_records": len(results),
        "n_parse_ok": sum(1 for r in results if r["parse_ok"]),
        "field_accuracy": {},
    }
    for field in ("type", "subject", "comparator", "is_requirement", "epistemic_status", "value_loose"):
        correct = sum(1 for r in results if r.get("scores", {}).get(field) is True)
        summary["field_accuracy"][field] = (correct, len(results))
    (args.out / f"summary_{args.gold.stem}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(json.dumps(summary["field_accuracy"], indent=2))


if __name__ == "__main__":
    main()