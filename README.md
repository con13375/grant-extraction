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
- [x] **Variant A (prompt-only)** baseline (`variant-a-baseline` tag)
- [x] **Variant B (RAG)** baseline (`variant-b-baseline` tag)
- [x] **Variant C (LoRA)** rehearsal: train→adapter→eval pipeline works
      end-to-end on 32 examples (`variant-c-rehearsal` tag)
- [x] **Variant C (SFT)** reported run: 288 prompt-variant pairs (32 gold
      records × 8 variants, v3 format), held-out `942439` eval
      (`variant-c-augmented` tag)
- [x] **Variant D (SFT + RAG)** reported run: augmented adapter + retrieved
      passages, held-out `942439` eval (`variant-d` tag)
- [ ] Rule engine (neuro-symbolic phase)

The A–D comparison is complete. The headline: prompt-only extraction works
well on the gold-span oracle; retrieval costs ~3 records on `type`; the
augmented adapter closes the `value_loose`/`comparator` gap but not the
`subject` exact-match; and D (adapter + retrieval) is partially complementary
— the adapter's `comparator`/`epistemic_status` gains survive the switch to
retrieved passages, the `value_loose` gain is attenuated by retrieval noise.
The binding constraint is the chunk granularity (chunks can contain multiple
requirements), not the adapter.

## Data

Corpus: 4 BDNS grant calls, documented in `data/manifests/`. Each manifest
records the BDNS identifier, source URL, retrieval date, SHA-256, page count,
and licence terms. Raw PDFs and extracted text are gitignored; only the
manifests are tracked.

The processed documents (`data/processed/*.json`) carry per-page character
offsets, so every gold `evidence.span_start`/`span_end` resolves to an exact
slice of the normalized text. The gold set is split by document (never by
record within a document, per the project plan): 3 training documents and
1 held-out test document (`942439`).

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

**Held-out document `942439` (n=13), all four variants on the same eval**
— this is the like-for-like A–D comparison:

| variant | passage | model | type | subject | comparator | is_req | epi_status | value_loose |
|---|---|---|---|---|---|---|---|---|
| A | gold span | base | 10/13 | 0/13 | 6/13 | 13/13 | 9/13 | 4/13 |
| B | retrieved | base | 10/13 | 0/13 | 6/13 | 13/13 | 9/13 | 4/13 |
| C | gold span | adapter | 10/13 | 1/13 | 8/13 | 13/13 | 12/13 | 9/13 |
| D | retrieved | adapter | 9/13 | 1/13 | 8/13 | 13/13 | 12/13 | 6/13 |

(`subject` is exact match; the alias-mapped semantic number is ~11/13 for
C and D — the model emits semantically-correct free-form labels against the
gold's controlled vocabulary, and a manual reading of the 13 pairs finds
11/13 correct, with one inverted framing and one wrong-anchor.)

**Aggregate across all 4 documents (n=45)** for the A and B baselines:

| variant | parsed | type | subject | comparator | is_req | epi_status | value_loose |
|---|---|---|---|---|---|---|---|
| A (prompt-only) | 45/45 | 30 | 2 | 17 | 45 | 35 | 13 |
| B (RAG, k=1, dedup) | 45/45 | 27 | 1 | 15 | 42 | 38 | 10 |

The A-vs-B result: retrieval costs about 3 records on `type` relative to the
gold-span oracle, and the remaining gap is chunk granularity (some chunks
contain multiple requirements, and the model extracts the combined passage).

The C/D results are on the held-out `942439` only; the C-vs-A and D-vs-B
comparisons are on the 13-record subset (the A/B rows in the held-out table
are the `942439` subsets of those runs, not the 45-record aggregates).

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

# variant C: build SFT data, augment, train, evaluate
python scripts/sft/build_sft_data.py --gold data/gold --processed data/processed --out data/sft
python scripts/sft/augment_sft_data.py --train data/sft/train.jsonl --out data/sft/train_augmented.jsonl --variants 8
condor_submit scripts/jobs/train_lora.sub
condor_submit scripts/jobs/variant_c_eval.sub

# variant D (adapter + retrieval)
condor_submit scripts/jobs/variant_d_eval.sub