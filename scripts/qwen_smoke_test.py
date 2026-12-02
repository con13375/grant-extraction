import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = "/lhome/ific/d/dancon/LLModels/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"

# Absolute paths: HTCondor runs in a scratch CWD, not your repo
PASSAGE_PATH = "/lhome/ific/d/dancon/grant-extraction/data/processed/941264.json"
RUNS_DIR = "/lhome/ific/d/dancon/grant-extraction/runs"

TARGET_RECORD = "941264-2"

EXAMPLE_JSON = json.dumps({
    "requirement_id": "894743-06",
    "is_requirement": True,
    "negative_reason": None,
    "epistemic_status": "known",
    "task": "T1",
    "type": "numeric",
    "subject": "cuantia_excelencia.min_grade_average",
    "comparator": ">=",
    "value": 8.0,
    "unit": "points",
    "applicability": "computed over specified prior studies depending on level and course; corrective coefficients 1.17/1.11/1.05 apply for certain areas as per Art.8.2",
    "jurisdiction": "ES",
    "effective_from": None,
    "effective_to": None,
    "exceptions": [],
    "notes": "Quote breaks immediately before the enumerated list (a)-(e). If you prefer the span to cover the full rule, extend quote to include the first list item, but then find() must resolve the enumeration. Current form captures the threshold."
  }, indent=2, ensure_ascii=False)

doc = json.load(open(PASSAGE_PATH))
PASSAGE = doc["text"][9059:9217]

USER_CONTENT = f"""Extract the single requirement described in the passage below, as one JSON object matching the schema example.

## Schema example (from a different document, for shape only)
{EXAMPLE_JSON}

## Instructions
- Emit exactly one JSON object with these fields: requirement_id, is_requirement, negative_reason, epistemic_status, type, subject, comparator, value, unit, applicability, jurisdiction, effective_from, effective_to, exceptions.
- Output ONLY the JSON object. No prose, no markdown fences.
- If a field does not apply, use null (or [] for exceptions).
- Omit the evidence field entirely for this task.

## Document passage
{PASSAGE}

## JSON
"""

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
print(f"cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"gpu: {torch.cuda.get_device_name(0)}, "
          f"mem free {free/1e9:.1f} GB / total {total/1e9:.1f} GB")

messages = [
    {"role": "system", "content": "You are a precise extraction engine. Output only valid JSON."},
    {"role": "user", "content": USER_CONTENT},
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
raw_output = tokenizer.decode(generated_ids, skip_special_tokens=True)
print(raw_output)

result = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "revision": REVISION,
    "target_record": TARGET_RECORD,
    "passage": PASSAGE,
    "user_content": USER_CONTENT,
    "decoding": {
        "max_new_tokens": 1024, "do_sample": False, "dtype": str(dtype),
    },
    "device": str(model.device),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "elapsed_seconds": elapsed,
    "raw_output": raw_output,
    "generated_tokens": int(generated_ids.shape[-1]),
    "input_tokens": int(inputs["input_ids"].shape[-1]),
}
Path(RUNS_DIR).mkdir(parents=True, exist_ok=True)
path = Path(RUNS_DIR) / f"smoke_test_{time.strftime('%Y%m%dT%H%M%S')}.json"
path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
print(f"saved {path}")