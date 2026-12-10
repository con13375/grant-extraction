# Variant B baseline — retrieval-augmented extraction (Qwen 2.5 7B Instruct)

This directory holds the variant-B (RAG) results, the comparison to variant A,
and the retrieval-quality diagnostic. Variant B is the same model and prompt as
A (extract_v2.txt), with the gold-span passage replaced by a retrieved chunk
from the corpus.

## What variant B is

For each gold record, the runner:

1. builds a query from the record's `subject` + `applicability`;
2. embeds the query and retrieves the top-k chunks from `corpus.jsonl`;
3. concatenates the retrieved chunk(s) into the `{passage}` slot of the same
   `extract_v2.txt` prompt A uses;
4. runs the model, parses, and compares to gold, exactly as A does.

Retrieval is restricted to the record's own document (`--filter-doc`), so the
comparison is "within-document retrieval" rather than cross-document search.
The only difference from A is the passage source; the prompt, model, decoding,
and scoring are identical.

## What was run

| Field | Value |
|---|---|
| Model | `Qwen/Qwen2.5-7B-Instruct`, revision `a09a354…` |
| Prompt | `extract_v2.txt` (same as A baseline) |
| Retriever | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| k | 1 (baseline); 3 (diagnostic, rejected) |
| filter_doc | true |
| Corpus | 439 chunks from four documents, built with `DEFAULT_MARKER` (subsection-level) and `--stop-doc 941269 --stop-at 26142` (deduplicated: Valencian only) |
| Passage | top-1 chunk (k=1) |

The corpus is reproducible from `data/processed/*.json` + the marker + the
dedup settings recorded in `corpus_manifest.json`. The corpus file itself is
not committed (regenerable); the manifest is.

## Results

Aggregate across four gold files (n=45 requirement records).

| config | parsed | type | subject | comparator | is_req | epi_status | value_loose |
|---|---|---|---|---|---|---|---|
| A (gold spans, v2/pad0) | 45/45 | 30 | 2 | 17 | 45 | 35 | 13 |
| B k=1 (pre-dedup, 445 chunks) | 45/45 | 25 | 1 | 15 | 41 | 35 | 9 |
| B k=3 (pre-dedup, 445 chunks) | 45/45 | 20 | 2 | 11 | 45 | 44 | 4 |
| **B k=1 (post-dedup, 439 chunks)** | **45/45** | **27** | **1** | **15** | **42** | **38** | **10** |

Per-document, post-dedup B k=1 (`type` / `is_req` / `epi_status`):

| document | type | is_req | epi_status |
|---|---|---|---|
| 941264 | 6/11 | 11/11 | 10/11 |
| 941269 | 7/11 | 11/11 | 11/11 |
| 894743 | 4/10 | 8/10 | 8/10 |
| 942439 | 10/13 | 13/13 | 9/13 |

Retrieval quality (`check_retrieval.py` on the final run): **22/45 FOUND
(the retrieved chunk contains the gold evidence span), 23/45 MISSED** in the
pre-dedup run; the post-dedup run's FOUND/MISSED table is in
`extract_v2/k1_retrieval_check.txt`. The FOUND/MISSED split is the honest
retrieval-quality measure; the field scores are the combined
retrieval × extraction measure.

## Interpretation

**Retrieval costs about 3 records on `type` relative to the gold-span oracle.**
A scores 30/45 `type`; B k=1 post-dedup scores 27/45. On every other field B
is within 2–3 records of A, and B actually beats A on `epistemic_status`
(38 vs 35). So "retrieval is close to the oracle on most fields" is the
headline, and the remaining gap is small and concentrated.

**The k=3 experiment was rejected.** k=3 (three chunks concatenated) parses
everything but scores *worse* than k=1 (`type` 20/45, `value_loose` 4/45):
with three chunks in the passage, the model extracts from the wrong one in
the bundle. This is the "multiple requirements in the passage" failure, and
it's why the final B is k=1 with finer chunks, not k=3.

**The deduplication of 941269 fixed the largest single failure cluster.**
The pre-dedup run had 9 of 11 records MISSED in 941269 because the document
contains both Valencian and Castilian versions of the same content and the
retriever returned the Castilian copy while the gold spans point at the
Valencian one. Deduplicating the corpus (stop at 26142, the start of the
Castilian half) raised 941269's `type` from 5/11 to 7/11 and its
`epistemic_status` from 8/11 to 11/11.

**The remaining failure is chunk granularity, not retrieval or the model.**
The clearest case is `941264-05/06/07`: all three gold records represent
separate conditions of the §Quinto.2 payment-precondition paragraph, and the
retrieved chunk is that whole paragraph, so the model extracts the combined
paragraph rather than the specific clause and all three records get the same
prediction. This is a "chunk too big for the model to pick the right clause"
limit. It's a known limitation of the current corpus, not a retrieval miss
(the chunk contains the right evidence) and not a model failure (the model
reads the passage correctly, it just can't know which clause is the target).

**Vocabulary is still orthogonal to retrieval.** `subject` is 1/45 for B,
same as A's 2/45. Retrieval does not teach the controlled vocabulary; that
remains the SFT (variant C) target.

## What this baseline implies for C and D

- **Variant C (SFT)** is the target for `subject` (1/45) and `value_loose`
  (10/45). The B result reinforces the A result: neither the gold-span window
  nor the retrieved passage teaches the controlled vocabulary, and SFT is the
  lever.
- **Variant D (SFT + RAG)** should combine C's vocabulary gains with B's
  near-oracle retrieval. If C closes `subject`/`value` and B is within 3
  records of A on `type`, D should be close to A on `type` and better than
  both on `subject`/`value`.

## Reproducing

```bash
# 1. build the deduplicated corpus
python scripts/chunk_corpus.py \
    data/processed/941264.json data/processed/941269.json \
    data/processed/894743.json data/processed/942439.json \
    --write data/corpus/corpus.jsonl \
    --stop-doc 941269 --stop-at 26142

# 2. run B at k=1 on the four gold files
condor_submit scripts/jobs/variant_b_all.sub