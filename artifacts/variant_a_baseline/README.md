# Variant A baseline — prompt-only extraction (Qwen 2.5 7B Instruct)

This directory holds the frozen variant-A baseline for the grant-requirement
extraction benchmark. It is the reference against which variants B (RAG),
C (SFT), and D (SFT+RAG) will be compared.

The current baseline is **`extract_v2.txt` at `PASSAGE_PAD = 0`**. It supersedes
the earlier `extract_v1.txt` runs, which are kept in `extract_v1/` as the
"before" side of the v1→v2 comparison (see "What was tried" below).

## What variant A is

Prompt-only extraction. For each gold record, the runner:

1. takes the record's `evidence.span_start`/`span_end` from the processed
   document text;
2. builds a passage `text[span_start - pad : span_end + pad]`;
3. substitutes the passage into a fixed prompt template (`prompts/extract_v2.txt`)
   together with two schema examples (`prompts/example_document.json` and
   `prompts/example_boolean.json`) and a fixed system message (`prompts/system.txt`);
4. asks the model for one JSON object describing the requirement in the passage;
5. parses the output and compares it field-by-field to the gold record.

No retrieval, no adapter, no training. The passage window is centered on the
gold evidence span, so variant A measures "extraction given the correct
passage location," not retrieval or segmentation. Variant B replaces the
gold-span window with a retrieved window, isolating the retrieval effect.

## What was run

| Field | Value |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct` |
| Revision | `a09a35458c702b33eeacc393d103063234e8bc28` |
| Precision | `torch.bfloat16` |
| Hardware | NVIDIA A100 (HTCondor `+UseNvidiaA100 = True`) |
| Decoding | greedy (`do_sample=False`), `max_new_tokens=1024` |
| Prompt (baseline) | `prompts/extract_v2.txt` with `example_document.json` + `example_boolean.json` |
| Prompt (superseded) | `prompts/extract_v1.txt` with `example_document.json` only |
| Passage window | `PASSAGE_PAD = 0` (baseline); 100 and 200 recorded as a sweep |
| Hub kernels | disabled (`USE_HUB_KERNELS=0`); PyTorch RMSNorm fallback |
| Corpus | 4 gold files (941264, 941269, 894743, 942439), 45 requirement records; negatives skipped |

Each run writes per-record JSONs and `summary_<docid>.json` to
`runs/variant_a/<prompt>/pad<pad>/`. The summaries in this directory are
curated copies of those files.

## Results

Counts are "fields correct / total records" (`n = 45` aggregate across the
four gold files). `parsed` is the number of records where the model produced
parseable JSON.

| prompt | pad | parsed | type | subject | comparator | is_req | epi_status | value_loose |
|---|---|---|---|---|---|---|---|---|
| v1 | 0 | 31/45 | 6 | 3 | 13 | 30 | 25 | 1 |
| v1 | 100 | 20/45 | 4 | 2 | 8 | 16 | 12 | 0 |
| v1 | 200 | 18/45 | 4 | 0 | 6 | 16 | 10 | 1 |
| **v2** | **0** | **45/45** | **30** | **2** | **17** | **45** | **35** | **13** |
| v2 | 100 | 45/45 | 24 | 3 | 13 | 42 | 27 | 12 |
| v2 | 200 | 45/45 | 27 | 1 | 18 | 42 | 33 | 8 |

Per-document parse rates (`parsed/n`) for the baseline (v2, pad=0):

| document | parsed |
|---|---|
| 941264 | 11/11 |
| 941269 | 11/11 |
| 894743 | 10/10 |
| 942439 | 13/13 |

## Interpretation

**The baseline parses every record and gets `type` and `epistemic_status`
right most of the time.** v2/pad0: 45/45 parsed, `is_requirement` 45/45,
`epistemic_status` 35/45, `type` 30/45, `comparator` 17/45, `value_loose`
13/45, `subject` 2/45.

**The two remaining gaps are `subject` and `value_loose`.** `subject` is
2/45 — the model produces free-form labels (`justification_documentation`,
`candidature_documents`) rather than the gold's controlled vocabulary
(`submitted_documents`). `value_loose` is 13/45 — the model produces
full-sentence values or example-derived slugs rather than the short
category IDs. Both are vocabulary gaps, not comprehension gaps: the model
reads the passage correctly and expresses the answer in its own idiom.
These are the fields variant C (SFT) is designed to close by training on
`(passage, gold)` pairs.

**`type` and `comparator` are classification errors.** 30/45 and 17/45.
These require the model to decide *what kind* of requirement the passage
describes (a boolean? a numeric? a date?), and prompt-only classification
gets it wrong a third of the time. It's an open question whether SFT
fixes these (the training data teaches the distinctions) or whether
they're a model-capability limit.

## What was tried and what it changed

**Single-example → two-example prompt (v1 → v2).** v1 used one `document`-type
example. On `941269`, which is mostly non-`document` requirements, the model
returned `null` on 7/11 records: the passages were clean single sentences,
but the model had no example of what a boolean or numeric requirement looks
like, so it bailed. Adding a second `boolean`-type example (v2) raised
941269's parse rate from 5/11 to 11/11 and `type` from 3 to 7, and the
aggregate parse rate from 31/45 to 45/45. This is the largest single finding
in the variant-A work: **a single-type example does not generalize across
requirement types; a two-type example does.**

**Pad sweep (0, 100, 200).** Under v1, pad=0 was clearly best (31/45 parsed
vs 20 and 18 at the wider pads): the narrower window made the type mismatch
legible, and the model answered more often. Under v2, the parse rate is
45/45 at every pad — the pad no longer affects parsing. It still affects
accuracy (`type` is best at pad=0, `value_loose` best at pad=0), but the
effect is smaller. **v2/pad0 is the baseline**; pad=100 and pad=200 are kept
as the sweep record.

**Prompt design (during smoke test, before v1).** The initial prompt produced
bare `null` for the smoke-test target. Adding a trailing open brace
(`## JSON\n{`) and an instruction that the top-level output is always an
object produced a valid object. This is carried into both v1 and v2.

## What this baseline implies for B, C, D

- **Variant B (RAG)** is now a test of accuracy, not parse rate: v2 parses
  everything, so B's effect is on whether retrieved passages improve
  `type`/`comparator`/`value` scores. The comparison is cleaner than it
  would have been under v1.
- **Variant C (SFT)** is the candidate for closing `subject` (2/45) and
  `value_loose` (13/45). The prediction is specific: training on
  `(passage, gold)` pairs should move those fields; if it doesn't, the SFT
  hypothesis is in trouble.
- **Variant D (SFT + RAG)** tests complementarity.

## Reproducing

```bash
# from the repo root:
condor_submit scripts/jobs/variant_a_all.sub
# (runs the four gold files for each (pad, prompt) combination in the queue)