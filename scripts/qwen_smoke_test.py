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

EXAMPLE_JSON = json.dumps(  {
    "requirement_id": "942439-13",
    "is_requirement": True,
    "negative_reason": None,
    "epistemic_status": "known",
    "task": "T1",
    "type": "document",
    "subject": "submitted_documents",
    "comparator": "contains",
    "value": [
      "dni",
      "libro_de_familia",
      "certificado_de_convivencia",
      "autorizacion_visita_vivienda_anexo_I",
      "documentacion_ingresos",
      "documentacion_titularidad_vivienda",
      "declaracion_responsable_no_otra_vivienda_anexo_III",
      "declaracion_responsable_art13_anexo_III",
      "declaracion_responsable_no_otras_ayudas_anexo_I",
      "convenio_o_sentencia_divorcio_si_aplica",
      "presupuesto_de_obras",
      "modelo_alta_terceros"
    ],
    "unit": None,
    "applicability": "required with the application form (Anexo I); presented at Registro General or via sede electrónica; income documentation varies by employment status (unemployed, pensioner, employed, self-employed, student, other income, disability, dependency, gender/domestic violence victim)",
    "jurisdiction": "ES-CN",
    "effective_from": None,
    "effective_to": None,
    "exceptions": [],
    "notes": "The full list spans pages 10-11 with sub-items (income docs have 9 sub-variants). Quote anchors the introducer; value enumerates the categories. If you want the span to cover the full list, quote a longer anchor — but it likely crosses page boundaries and may not resolve cleanly. Consider splitting into 2-3 records (identity/household docs; income docs; title docs + declarations + budget + bank) for atomicity and to make scoring per-item meaningful."
  }, indent=2, ensure_ascii=False)

doc = json.load(open(PASSAGE_PATH))
PASSAGE = doc["text"][9059:9217]

USER_CONTENT = f"""Extract the single requirement described in the passage below, as one JSON object matching the schema example

## Schema example (from a different document, for shape only)
{EXAMPLE_JSON}

## Instructions
- Emit exactly one JSON object with these fields: requirement_id, is_requirement, negative_reason, epistemic_status, type, subject, comparator, value, unit, applicability, jurisdiction, effective_from, effective_to, exceptions.
- Output ONLY the JSON object. No prose, no markdown fences.
- Every field must be present. Use null only for fields that genuinely have no value for this requirement (e.g. `comparator` for a boolean), and [] for `exceptions` when there are none.
- The top-level output is always a JSON object, never null.
- Omit the evidence field entirely for this task.
- This passage describes a document the applicant must submit. Expect `type: "document"`, `subject: "submitted_documents"`, `comparator: "contains"`.

## Document passage
{PASSAGE}
\n\n## JSON\n{{"""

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

# NOTE: This prompt is inline for the smoke test only. It is the predecessor of
# prompts/extract_v1.txt (which is the canonical prompt for variants A-D).
# The smoke-test result at runs/smoke_test_<timestamp>.json records the exact
# user_content that produced it. If the two ever diverge, the file version in
# prompts/ is authoritative for the benchmark; this is a historical artifact.