# Variant A baseline — prompt-only extraction (Qwen 2.5 7B Instruct)

This directory holds the frozen variant-A baseline for the grant-requirement
extraction benchmark. It is the reference against which variants B (RAG),
C (SFT), and D (SFT+RAG) will be compared.

## What variant A is

Prompt-only extraction. For each gold record, the runner:

1. takes the record's `evidence.span_start`/`span_end` from the processed
   document text;
2. builds a passage `text[span_start - 100 : span_end + 100]`;
3. substitutes the passage into a fixed prompt template (`prompts/extract_v1.txt`)
   together with a single fixed schema example (`prompts/example_document.json`)
   and a fixed system message (`prompts/system.txt`);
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
| Hardware | NVIDIA A100 (assigned by HTCondor via `+UseNvidiaA100 = True`) |
| Decoding | greedy (`do_sample=False`), `max_new_tokens=1024` |
| Prompt | `prompts/extract_v1.txt` (template), `prompts/example_document.json` (single `document`-type example), `prompts/system.txt` |
| Passage window | `PASSAGE_PAD = 100` characters on each side of the evidence span |
| Hub kernels | disabled (`USE_HUB_KERNELS=0`) to avoid Triton JIT requiring the system linker on compute nodes; the model falls back to the standard PyTorch RMSNorm. Weights and inference logic are unchanged. |
| Corpus | 4 gold files (`941264`, `941269`, `894743`, `942439`), all `is_requirement: true` records; negative records are skipped |

Each run is a separate invocation of `scripts/variant_A.py` on one gold file,
writing per-record JSONs and `summary_<docid>.json` to `runs/variant_a/`.
The four summaries in this directory are copies of those files.

## Results

Counts are "fields correct / total records." `n` is the number of requirement
records in the gold file; negatives are skipped and not counted.

| Gold file | n | parsed | type | subject | comparator | is_requirement | epistemic_status | value_loose | in tok | out tok | sec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 941264 | 11 | 7 | 1 | 0 | 3 | 7 | 6 | 1 | 7987 | 1257 | 35.7 |
| 941269 | 11 | 4 | 2 | 2 | 1 | 4 | 3 | 0 | 8253 | 672 | 20.8 |
| 894743 | 10 | 3 | 0 | 0 | 1 | 2 | 1 | 0 | 7549 | 342 | 9.8 |
| 942439 | 13 | 8 | 1 | 1 | 4 | 6 | 3 | 0 | 9792 | 1024 | 27.6 |
| **total** | **45** | **22** | **4** | **3** | **9** | **19** | **13** | **1** | **33581** | **3295** | **93.9** |

As fractions of the 45 requirement records:

- parsed: **22/45 (49%)**
- `type`: 4/45 (9%)
- `subject`: 3/45 (7%)
- `comparator`: 9/45 (20%)
- `is_requirement`: 19/45 (42%)
- `epistemic_status`: 13/45 (29%)
- `value_loose`: 1/45 (2%)

## Interpretation

**The parse rate dominates.** 22 of 45 records produce parseable JSON; the
other 23 are `null` or empty. The null rate is consistent across documents
(7/11, 4/11, 3/10, 8/13) and is the largest single source of lost accuracy.
Downstream fields (`is_requirement` 19/45, `epistemic_status` 13/45) track
the parse rate closely, because a `null` output scores as a miss for every
field. `is_requirement` in particular is near-perfect *conditional on
parsing* and uninformative overall; it should be read as a parse-rate proxy
for this baseline, not as requirement-classification accuracy.

**The vocabulary fields are near-zero across all four documents.** `subject`
3/45 and `value_loose` 1/45. The model produces free-form labels and
full-sentence values; the gold uses controlled category IDs and short
identifiers; there is no overlap under the loose set match. This is uniform
across documents and is the gap variant C (SFT) is designed to close by
training on `(passage, gold)` pairs.

**`type` and `comparator` are low and uneven.** 4/45 and 9/45. These fields
require the model to classify the requirement (is this a `date`? a `boolean`?
a `membership`?), and prompt-only classification is the second-largest
failure after the parse rate. The per-document spread (941269 2/11 `type`
vs. 894743 0/10) is within noise at n=10–13 and should not be over-read.

## What was tried and what it changed

**Window width (single-variable change, 941264 only).** The first run used
`PASSAGE_PAD = 400` and produced 4/11 parsed. Diagnosis of the per-record
outputs showed the nulls were **not** type-correlated; they correlated with
windows dominated by non-requirement context (recitals, cross-references,
unrelated obligations). Reducing the pad to 100 raised parsed records from
4/11 to 7/11 and `is_requirement` from 4/11 to 7/11 on the same document,
confirming the diagnosis. Vocabulary fields were unaffected by the change,
as expected. The four-file baseline above uses `PASSAGE_PAD = 100`.

**Prompt design (during smoke test, before this baseline).** The initial
prompt produced bare `null` for the smoke-test target. Adding a trailing
open brace (`## JSON\n{`) and an instruction that the top-level output is
always an object, and swapping the schema example to a `document`-type
record, produced a valid object with the correct `type`/`subject`/`comparator`.
This is the prompt that `prompts/extract_v1.txt` records.

## What this baseline implies for B, C, D

- **Variant B (RAG)** tests whether a better passage source raises the parse
  rate. If the nulls are partly "the model does not think this window
  contains a requirement," retrieval that returns a more clearly relevant
  passage should help. B1 (retrieve for the record) keeps the per-record
  loop and isolates the retrieval effect.
- **Variant C (SFT)** tests whether training on `(passage, gold)` pairs closes
  the vocabulary gap. The prediction is specific: `subject` and `value_loose`
  should move; if they do not, the SFT hypothesis is in trouble.
- **Variant D (SFT + RAG)** tests complementarity. If C closes the vocabulary
  gap and B raises the parse rate, D should show both improvements; if
  D ≈ max(B, C), the two mechanisms are substitutes.

## Reproducing

```bash
# from the repo root, on a machine that can see /lhome:
condor_submit scripts/jobs/variant_a_all.sub
# (the submit file points at scripts/jobs/run_variant_a_all.sh, which loops
#  over the four gold files with USE_HUB_KERNELS=0 set)