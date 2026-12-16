# Variant D — augmented adapter + retrieved passages

This directory holds the variant-D result: the variant-C augmented LoRA
adapter combined with the variant-B retriever, evaluated on the held-out
document `942439`. It completes the A–D comparison.

## What variant D is

For each gold record, the runner:

1. builds a query from the record's `subject` + `applicability` (the same
   query as variant B);
2. retrieves the top-1 chunk from the deduplicated corpus (same retriever,
   same `k=1`, same `--filter-doc` as B);
3. inserts the retrieved chunk into the `{passage}` slot of the `extract_v3.txt`
   prompt (same prompt as C);
4. runs the base model + the variant-C augmented adapter;
5. parses and scores against gold, exactly as B and C do.

The two things combined: B's passage (retrieved, not gold span) and C's model
(adapter, not base). Everything else — the corpus, the query, the prompt, the
scoring — is identical to the B and C runs.

## What was run

| Field | Value |
|---|---|
| Model | Qwen 2.5 7B Instruct, revision `a09a354…` + augmented LoRA adapter |
| Adapter | `runs/variant_c_augmented/lora-adapter` (LoRA r=16, alpha=32, q/k/v/o) |
| Prompt | `extract_v3.txt` (same as C) |
| Retriever | `paraphrase-multilingual-MiniLM-L12-v2`, k=1, `--filter-doc` |
| Corpus | 439 chunks, deduplicated (`941269` truncated at 26142) |
| Eval | `942439` (held-out document), 13 requirement records |

## Results (held-out 942439, n=13)

| variant | passage | model | type | subject | comparator | is_req | epi_status | value_loose |
|---|---|---|---|---|---|---|---|---|
| A | gold span | base | 10/13 | 0/13 | 6/13 | 13/13 | 9/13 | 4/13 |
| B | retrieved | base | 10/13 | 0/13 | 6/13 | 13/13 | 9/13 | 4/13 |
| C | gold span | adapter | 10/13 | 1/13 | 8/13 | 13/13 | 12/13 | 9/13 |
| D | retrieved | adapter | 9/13 | 1/13 | 8/13 | 13/13 | 12/13 | 6/13 |

(`subject` is exact match; the alias-mapped semantic number is ~11/13 for
C and D, not shown here. The A and B rows are the `942439` subsets of those
runs' summaries.)

## Interpretation

**D is close to C on most fields, and above B on three of four.** Compared
to C: `comparator` 8/13 (same), `epistemic_status` 12/13 (same), `subject`
1/13 (same), `type` 9/13 (one below C's 10/13), `value_loose` 6/13 (three
below C's 9/13). Compared to B: `comparator` +2, `epistemic_status` +3,
`value_loose` +2, `type` −1.

So: **the adapter's `comparator` and `epistemic_status` gains survive the
switch from gold spans to retrieved passages; the `value_loose` gain does
not.** D > B on three fields (so the adapter helps on top of retrieval),
but D < C on `value_loose` (so the vocabulary gain is attenuated by the
retrieval noise). The combination is partially complementary, with the
retrieval quality as the binding constraint.

## Why value_loose drops: the retrieval mechanism

The per-record `retrieved` fields show the cause. For 4–5 records the
retrieved chunk is the **wrong requirement's passage**, and the model
extracts the wrong requirement's value:

- `942439-04` and `942439-05` both retrieve `942439-017` (the §4.1.1.a
  title/usufruct + residence chunk). `-04`'s evidence is in that chunk;
  `-05`'s is not (it is the next condition, `no other dwelling`). The model
  extracts `-04`'s requirement for both, and `-05`'s `value_loose` is false.
- `942439-09` retrieves `942439-019` (the §4.1.2 income-threshold chunk);
  its gold evidence is the empadronamiento condition (§4.1.1.e), a different
  chunk. The model's answer is about the wrong requirement.
- `942439-12` retrieves `942439-031` (the document list); its gold evidence
  is the tax/SS declaration condition, a different chunk.

The adapter's vocabulary gain is real (C's `value_loose` 9/13), but it only
helps when the retrieved passage is the right one. When the passage is a
different requirement's chunk, the model produces a value for that
requirement, and the score for the target record is a miss regardless of the
vocabulary.

The `type` drop (10→9) is the same mechanism on one record: `942439-04`
retrieves chunk `017`, which contains the §4.1.1.a conditions, and the
model's `type` is for the chunk's requirement rather than for `-04`'s.

## What this implies

The A–D comparison is complete. The headline: **fine-tuning helps on top of
retrieval (D > B on `comparator`, `epistemic_status`, `value_loose`), but
retrieval quality — specifically the chunk granularity, where a chunk can
contain multiple requirements — limits how much of the adapter's vocabulary
gain survives.** The two interventions are partial complements, not
substitutes, and the binding constraint is the chunking, not the adapter.

The next lever is the chunking (item-level chunks
so each chunk contains exactly one requirement), not more SFT data or a
different adapter. The `subject` gap is a separate issue — it is a
free-form-label vs controlled-vocabulary problem, where the model's labels
are semantically correct (~11/13 under the alias map) but not exact-match;
the fix is a scoring policy (aliases) or more diverse training records, not
retrieval.

## Reproducing

```bash
python scripts/sft/variant_D_eval.py \
    data/gold/942439.json \
    --adapter runs/variant_c_augmented/lora-adapter \
    --corpus data/corpus/corpus.jsonl \
    --k 1 --filter-doc \
    --out runs/variant_d/eval