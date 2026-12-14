# Variant C augmented — LoRA on 288 prompt-variant pairs (v3 format)

## What was run
- Adapter: LoRA r=16, alpha=32, q/k/v/o projections, dropout 0.05, PEFT 0.22.0
- Augmentation: 32 gold records × 8 prompt-level variants (example-order swap,
  instruction paraphrase, field-order shuffle) = 288 training pairs;
  `augment_manifest.json` records the counts and the held-out-doc guard
  (`test_doc_excluded: 942439`).
- Training: 288 pairs (32 gold records × 8 prompt variants), 1 epoch, 96 s on A100, train loss 0.58
- Format fix (v3): completion has no leading `{` (continues the prompt's `{`),
  no `requirement_id`; prompt instruction list drops `requirement_id`
- Eval: held-out document `942439`, 13 records, same eval as A/B

## Result (held-out 942439, n=13)
| field | A | C rehearsal (32) | C augmented (288, v3) |
|---|---|---|---|
| type | 10 | 10 | 10 |
| subject (exact) | 0 | 1 | 1 |
| subject (semantic, alias map) | ? | ? | ~11 |
| comparator | 6 | 5 | 8 |
| is_requirement | 13 | 13 | 13 |
| epistemic_status | 9 | 12 | 12 |
| value_loose | 4 | 5 | 9 |

## Interpretation
Augmentation improved `value_loose` (5→9) and `comparator` (5→8); `type` and
`epistemic_status` unchanged; `subject` exact-match stayed at 1/13 but a manual
reading of the 13 pairs finds 11/13 semantically correct (the model emits
free-form labels, the gold uses a controlled vocabulary). The alias map
(`subject_aliases.json`) is the semantic-scoring artifact; it should be applied
to A and B too for a like-for-like comparison.

Two subject exceptions: `942439-06` has an inverted framing
(`economic_self_sufficiency_precondition` vs `insufficient_economic_resources`),
and `942439-10` is wrong (`subvention_character` vs the tax/SS condition).