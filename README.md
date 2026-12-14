# Grant Extraction

A research prototype for extracting structured requirements from Spanish
public-grant documents (BDNS/BOE) with exact source citations.

## What this is

This project compares several approaches — prompt-only, RAG, supervised
fine-tuning (LoRA/QLoRA), and a neuro-symbolic rule engine — for turning
administrative grant documents into structured, machine-checkable
requirements.

The core design principle: **every extracted fact must carry a verifiable
citation back to the source text.** The gold schema enforces this — a
`Requirement` carries an `Evidence` object pointing at a character span in
the original document, and every gold span is verified to resolve exactly.

## Status (as of December 2026)

- [x] Repository skeleton and packaging (`pyproject.toml`, `src/` layout)
- [x] Pydantic schema for requirements and evidence spans
- [x] PDF ingestion CLI (`grant-extract ingest`) with per-page offsets
- [x] Source manifests for 4 BDNS documents (`data/manifests/`) with
      BDNS id, URL, retrieval date, SHA-256, page count, licence
- [x] Frozen gold set: 4 documents, 45 requirement records, schema-validated,
      all evidence spans verified (`gold-v1` tag)
- [x] **Variant A (prompt-only)** baseline: 45/45 parsed, `type` 30/45,
      `subject` 2/45, `epistemic_status` 35/45 (`variant-a-baseline` tag)
- [x] **Variant B (RAG)** baseline: 45/45 parsed, `type` 27/45,
      `subject` 1/45, `epistemic_status` 38/45, within 3 records of A on
      `type`; remaining gap is chunk granularity (`variant-b-baseline` tag)
- [x] **Variant C (LoRA)** rehearsal: train→adapter→eval pipeline works
      end-to-end on 32 examples; no vocabulary improvement on the held-out
      document (expected at this data size) (`variant-c-rehearsal` tag)
- [x] **Variant C (SFT)** reported run: performed with 32 dataset augmented * 8 = 256 elements
- [ ] **Variant D (SFT + RAG)**
- [ ] Rule engine (neuro-symbolic phase)

## Data

Corpus: 4 BDNS grant calls, documented in `data/manifests/`. Each manifest
records the BDNS identifier, source URL, retrieval date, SHA-256, page count,
and licence terms. Raw PDFs and extracted text are gitignored; only the
manifests are tracked.

The processed documents (`data/processed/*.json`) carry per-page character
offsets, so every gold `evidence.span_start`/`span_end` resolves to an exact
slice of the normalized text. The gold set is split by document (never by
record within a document, per the project plan): 3 training documents and
1 held-out test document.

Annotation conventions: `docs/annotation_guide.md` (in progress). The key
decisions: `is_requirement` / `negative_reason` distinguish requirements
from procedural text; `epistemic_status` (`known`/`unknown`/`ambiguous`)
describes the requirement representation; compliance is evaluator-side and
never a gold field; `type: "document"` is an extension beyond the plan's
four types.

Ingestion notes: `docs/ingestion_notes.md` (in progress) records
extraction failures — notably that bilingual Castellano/Valencian PDFs
contain duplicated content, so the corpus is deduplicated by truncating at
the start of the second language's half.

## Results so far

Aggregate over 45 requirement records across 4 documents. `parsed` is
records where the model produced valid JSON; the rest are field accuracy.

| variant | parsed | type | subject | comparator | is_req | epi_status | value_loose |
|---|---|---|---|---|---|---|---|
| A (prompt-only) | 45/45 | 30 | 2 | 17 | 45 | 35 | 13 |
| B (RAG, k=1, dedup) | 45/45 | 27 | 1 | 15 | 42 | 38 | 10 |
| C (LoRA, 32-example rehearsal, held-out doc) | 13/13 | 10 | 1 | 5 | 13 | 12 | 5 |

The A-vs-B result: retrieval costs about 3 records on `type` relative to
the gold-span oracle, and the remaining gap is chunk granularity (some
chunks contain multiple requirements, and the model extracts the combined
passage). The C result is a pipeline rehearsal, not the reported SFT
result; the adapter was trained on 32 examples and evaluated on a
held-out document it never saw, and it did not close the vocabulary gap
(`subject` 1/13, `value_loose` 5/13).

## How to run

```bash
# install (editable)
pip install -e .

# smoke test
grant-extract hello

# ingest a PDF
grant-extract ingest data/raw/894743.pdf --out data/processed/894743.json

# build the retrieval corpus (deduplicated, subsection-level chunks)
python scripts/chunk_corpus.py data/processed/*.json \
    --write data/corpus/corpus.jsonl \
    --stop-doc 941269 --stop-at 26142

# variant A (prompt-only)
condor_submit scripts/jobs/variant_a_all.sub

# variant B (RAG)
condor_submit scripts/jobs/variant_b_all.sub

# variant C: build SFT data, train, evaluate
python scripts/sft/build_sft_data.py --gold data/gold --processed data/processed --out data/sft
condor_submit scripts/jobs/train_lora.sub
condor_submit scripts/jobs/variant_c_eval.sub