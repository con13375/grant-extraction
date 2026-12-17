# Phase E smoke test — deterministic rule evaluator on the held-out `942439` rules

This directory holds the Phase E smoke test: the deterministic three-valued
rule evaluator run against the 13 held-out `942439` rules and two hand-built
applicant profiles. It proves the evaluator loop works before the full
Phase E comparison (extraction + direct-LLM baselines + the profile suite).

This is the evaluator-only smoke test: the rules come from the gold set, not
from the LLM extraction step. The full Phase E comparison adds the extraction
step, the direct-LLM and constrained-LLM baselines, and the profile suite.

# The evaluator

The evaluator takes a typed rule (a gold record minus `notes`/`task`) and an
applicant profile, and returns one of four outcomes:

- `satisfied` — the rule's condition is met by the profile;
- `not_satisfied` — the condition is not met;
- `cannot_determine` — the rule is a profile condition, but the profile
  attribute or the rule's structured `value` is missing (the three-valued
  "unknown");
- `not_a_condition` — the rule is a fact about the call or a document
  requirement, not a predicate on the applicant (excluded from the verdict).

The namespace gate (`applicant.` / `household.` / `beneficiary.` prefix on
`subject`) sends the non-condition rules to `not_a_condition` before the type
dispatch. This is why the prefix is dropped when building the input. 
The `boolean` branch checks `profile[attr] == value`; the `numeric`
branch applies `<=` / `>=` / `equals` with a null-value guard.

## Input and how it was produced

**Rules**: `data/rules/942439.json`, the 13 held-out gold records with
`notes` and `task` dropped, `evidence` kept, and a `profile_attr` field
derived from `subject` (the last dot-segment: `applicant.property_title_or_usufruct`
→ `property_title_or_usufruct`). Built by `scripts/rules/build_rules.py
--gold data/gold --out data/rules --doc 942439`.

The 13 rules split according to: actual conditions, requirements that are not profile conditions, and non-requirements.

**Profiles** (`profiles/`):

- `complete.json` — all 7 profile-condition attributes present;
- `missing_empadronamiento.json` — the same, with
  `empadronamiento_months_before_publication` removed.

## Expected input and output

| profile | not_a_condition | satisfied | cannot_determine | overall |
|---|---|---|---|---|
| `complete` | 5 | 7 | 1 (08, income threshold value null) | `needs_info` |
| `missing_empadronamiento` | 5 | 6 | 2 (08 + 09, empadronamiento absent) | `needs_info` |

The only per-rule difference between the two profiles is rule `942439-09`
(`satisfied` → `cannot_determine`). The full per-rule table is in
`smoke_test.txt` / `smoke_test.json`; the actual output matches the expected.

## Findings

The pipeline works and the simple test gave the expected result: the evaluator labeled the missing info on the second profile correctly.

This is the evaluator-only smoke test: the rules come from the gold set, not
from the LLM extraction step. The full Phase E comparison adds the extraction
step, the direct-LLM and constrained-LLM baselines, and the profile suite.

## Files

- `README.md` — this file
- `smoke_test.py` — driver (loads rules + profiles, runs the evaluator, prints the table)
- `evaluate_rules.py` — the deterministic evaluator (`evaluate_rule`, `overall_verdict`, `PROFILE_NAMESPACES`)
- `profiles/complete.json`, `profiles/missing_empadronamiento.json`
- `smoke_test.txt` — the printed per-rule output
- `smoke_test.json` — the same, structured

Code lives in `scripts/rules/`; the artifact holds the output and the profiles.

## Reproducing

```bash
python scripts/rules/build_rules.py --gold data/gold --out data/rules --doc 942439
python scripts/rules/smoke_test.py --rules data/rules/942439.json --profiles profiles