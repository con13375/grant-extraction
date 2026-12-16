#!/usr/bin/env python3
"""Variant D evaluation: augmented adapter + retrieved passage.

Same as variant_B.py (retrieve top-k chunks, same query, same scoring) but
the model is the base Qwen 2.5 7B + the variant-C augmented adapter.

Usage:
    python variant_D_eval.py data/gold/942439.json \
        --adapter runs/variant_c_augmented/lora-adapter \
        --corpus data/corpus/corpus.jsonl \
        --k 1 --filter-doc \
        --out runs/variant_d/eval
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from sentence_transformers import SentenceTransformer, util
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "/lhome/ific/d/dancon/LLModels/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
PROMPTS_DIR = Path("/lhome/ific/d/dancon/grant-extraction/prompts")
EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

PROMPT_EXAMPLES = {
    "extract_v3.txt": {
        "{EXAMPLE_DOCUMENT}": "example_document.json",
        "{EXAMPLE_BOOLEAN}": "example_boolean.json",
    },
}

# --- copy from variant_B.py unchanged ---
def load_prompt(template_name):
    system = (PROMPTS_DIR / "system.txt").read_text(encoding="utf-8").strip()
    template = (PROMPTS_DIR / template_name).read_text(encoding="utf-8")
    if template_name not in PROMPT_EXAMPLES:
        raise ValueError(f"no example mapping for {template_name!r}")
    for placeholder, fname in PROMPT_EXAMPLES[template_name].items():
        content = (PROMPTS_DIR / fname).read_text(encoding="utf-8").strip()
        template = template.replace(placeholder, content)
    return system, template

def load_corpus(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def build_query(record):
    parts = []
    if record.get("subject"):
        parts.append(record["subject"].replace("_", " "))
    if record.get("applicability"):
        parts.append(record["applicability"])
    if not parts:
        ev = record.get("evidence") or {}
        if ev.get("quote"):
            parts.append(ev["quote"])
    return " ".join(parts)

def retrieve(query, model, chunk_embeddings, chunks, k=1, doc_filter=None):
    q_emb = model.encode(query, convert_to_tensor=True, normalize_embeddings=True)
    scores = util.cos_sim(q_emb, chunk_embeddings)[0]
    if doc_filter is not None:
        mask = torch.tensor([c["document_id"] == doc_filter for c in chunks],
                            device=scores.device)
        scores = scores.masked_fill(~mask, -1.0)
    top = torch.topk(scores, k=min(k, len(chunks)))
    out = []
    for idx, score in zip(top.indices.tolist(), top.values.tolist()):
        c = dict(chunks[idx]); c["score"] = score
        out.append(c)
    return out

def parse_model_output(raw):
    t = raw.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        if t.endswith("```"):
            t = t[: -len("```")].rstrip()
    return json.loads(t)

def score_record(pred, gold):
    def eq(f):
        return pred.get(f) == gold.get(f)
    def value_match():
        pv, gv = pred.get("value"), gold.get("value")
        if pv is None and gv is None:
            return True
        if isinstance(gv, list) and isinstance(pv, list):
            return len(set(pv) & set(gv)) > 0
        return pv == gv
    return {"type": eq("type"), "subject": eq("subject"),
            "comparator": eq("comparator"), "is_requirement": eq("is_requirement"),
            "epistemic_status": eq("epistemic_status"), "value_loose": value_match()}

# --- end copied part ---

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gold", type=Path)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--corpus", type=Path,
                    default=Path("/lhome/ific/d/dancon/grant-extraction/data/corpus/corpus.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("runs/variant_d/eval"))
    ap.add_argument("--prompt-version", default="extract_v3.txt")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--filter-doc", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    system, user_template = load_prompt(args.prompt_version)

    chunks = load_corpus(args.corpus)
    print(f"corpus: {len(chunks)} chunks")
    embed_model = SentenceTransformer(EMBED_MODEL)
    chunk_embeddings = embed_model.encode(
        [c["text"] for c in chunks], convert_to_tensor=True,
        normalize_embeddings=True, show_progress_bar=True)

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    if not gold:
        return

    dtype = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
             else torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, revision=REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, revision=REVISION, device_map="auto", dtype=dtype)
    model = PeftModel.from_pretrained(base, str(args.adapter))
    model.eval()
    print(f"device: {model.device}, dtype: {model.dtype}, adapter: {args.adapter}")

    results = []
    for rec in gold:
        rid = rec["requirement_id"]
        if not rec.get("is_requirement", True):
            print(f"[skip] {rid}: not a requirement"); continue

        query = build_query(rec)
        retrieved = retrieve(query, embed_model, chunk_embeddings, chunks, k=args.k,
                             doc_filter=(rec["evidence"]["document_id"] if args.filter_doc else None))
        passage = "\n\n".join(c["text"] for c in retrieved)
        retrieval_info = [{"chunk_id": c["chunk_id"], "score": round(c["score"], 4),
                           "span_start": c["span_start"], "span_end": c["span_end"]}
                          for c in retrieved]

        user_content = user_template.replace("{passage}", passage)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user_content}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt").to(model.device)

        t0 = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False,
                                     temperature=None, top_p=None, top_k=None)
        elapsed = time.time() - t0
        generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
        raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
        try:
            pred = parse_model_output(raw); parse_ok = isinstance(pred, dict) and bool(pred)
        except json.JSONDecodeError as e:
            pred = {"_parse_error": str(e), "_raw": raw}; parse_ok = False

        scores = score_record(pred, rec) if parse_ok else {}
        results.append({"requirement_id": rid, "query": query,
                        "retrieved": retrieval_info, "passage": passage,
                        "input_tokens": int(inputs["input_ids"].shape[-1]),
                        "generated_tokens": int(generated_ids.shape[-1]),
                        "elapsed_seconds": elapsed, "raw_output": raw,
                        "parse_ok": parse_ok, "pred": pred, "gold": rec, "scores": scores})
        (args.out / f"{rid}.json").write_text(
            json.dumps(results[-1], ensure_ascii=False, indent=2))
        print(f"[{rid}] parse_ok={parse_ok} retrieved={[r['chunk_id'] for r in retrieval_info]} scores={scores}")

    summary = {
        "gold_file": str(args.gold), "prompt_version": args.prompt_version,
        "adapter": str(args.adapter), "retriever": EMBED_MODEL,
        "k": args.k, "filter_doc": args.filter_doc,
        "model": "Qwen/Qwen2.5-7B-Instruct", "revision": REVISION,
        "dtype": str(dtype), "n_records": len(results),
        "n_parse_ok": sum(1 for r in results if r["parse_ok"]),
        "field_accuracy": {},
        "total_input_tokens": sum(r["input_tokens"] for r in results),
        "total_generated_tokens": sum(r["generated_tokens"] for r in results),
        "total_elapsed_seconds": sum(r["elapsed_seconds"] for r in results),
    }
    for field in ("type", "subject", "comparator", "is_requirement", "epistemic_status", "value_loose"):
        correct = sum(1 for r in results if r.get("scores", {}).get(field) is True)
        summary["field_accuracy"][field] = (correct, len(results))
    (args.out / f"summary_{args.gold.stem}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary["field_accuracy"], indent=2))

if __name__ == "__main__":
    main()