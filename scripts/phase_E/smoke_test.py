#!/usr/bin/env python3
"""Phase E smoke test: evaluate the held-out 942439 rules against two profiles.

Profile 1 (complete): all seven profile-condition attributes present.
Profile 2 (missing_empadronamiento): the empadronamiento attribute absent.

Expected:
  complete            -> 6 satisfied, 1 cannot_determine (income threshold value
                         is None in the gold), 6 not_a_condition, overall needs_info
  missing_empadronamiento -> 5 satisfied, 2 cannot_determine (empadronamiento
                         absent + income threshold), 6 not_a_condition, needs_info

Usage:
    python scripts/phase_E/smoke_test.py
    python scripts/phase_E/smoke_test.py --rules data/rules/942439.json \
        --profiles profiles --out artifacts/phase_e_smoke_test
"""
import argparse
import json
import sys
from pathlib import Path

# The evaluator lives next to this script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_rules import evaluate_rule, overall_verdict, PROFILE_NAMESPACES


def run_profile(rules, profile, profile_name):
    per_rule = []
    for r in rules:
        outcome = evaluate_rule(r, profile)
        per_rule.append({
            "requirement_id": r["requirement_id"],
            "subject": r.get("subject"),
            "type": r.get("type"),
            "outcome": outcome,
        })
    overall = overall_verdict(per_rule)
    return {"profile": profile_name, "per_rule": per_rule, "overall": overall}


def print_result(result):
    print(f"Profile: {result['profile']}")
    counts = {}
    for r in result["per_rule"]:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
        print(f"  {r['requirement_id']:14s} {r['outcome']:18s} "
              f"{r['type']:10s} {r['subject']}")
    print(f"  counts: {counts}")
    print(f"  overall: {result['overall']}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=Path, default=Path("data/rules/942439.json"))
    ap.add_argument("--profiles", type=Path, default=Path("profiles"))
    ap.add_argument("--out", type=Path, default=None,
                    help="if set, write smoke_test.json + smoke_test.txt here")
    args = ap.parse_args()

    rules = json.loads(args.rules.read_text(encoding="utf-8"))
    print(f"rules: {len(rules)} from {args.rules}")
    print()

    profiles = sorted(p for p in args.profiles.glob("*.json"))
    if not profiles:
        print(f"no profiles in {args.profiles}", file=sys.stderr)
        sys.exit(1)

    results = []
    for p in profiles:
        profile = json.loads(p.read_text(encoding="utf-8"))
        res = run_profile(rules, profile, p.stem)
        results.append(res)
        print_result(res)

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "smoke_test.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        lines = []
        for res in results:
            lines.append(f"Profile: {res['profile']}")
            for r in res["per_rule"]:
                lines.append(f"  {r['requirement_id']:14s} {r['outcome']:18s} "
                             f"{r['type']:10s} {r['subject']}")
            lines.append(f"  overall: {res['overall']}")
            lines.append("")
        (args.out / "smoke_test.txt").write_text("\n".join(lines), encoding="utf-8")
        print(f"wrote {args.out}/smoke_test.json and smoke_test.txt")


if __name__ == "__main__":
    main()