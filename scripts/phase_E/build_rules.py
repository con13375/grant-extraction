#!/usr/bin/env python3
"""Build the metadata-less gold set (rules) from the gold records.

Drops `notes` and `task` (annotation commentary / task tag), keeps the
requirement content + the evidence citation + the requirement_id.

Drops prefix of subject item namespaces (e.g. "applicant.property_title_or_usufruct" -> "property_title_or_usufruct").

Usage:
    python scripts/phase_E/build_rules.py --gold data/gold --out data/rules
"""
import argparse
import json
from pathlib import Path

DROP = {"notes", "task"}

def subject_to_attr(subject: str) -> str:
    """Map a gold `subject` to the profile attribute name.

    Gold subjects are namespaced (e.g. "applicant.property_title_or_usufruct",
    "household.no_other_dwelling"). The profile attribute is the last
    dot-separated segment: "property_title_or_usufruct", "no_other_dwelling".

    A subject with no namespace ("reintegro") returns itself.
    """
    if not subject:
        return subject
    return subject.rsplit(".", 1)[-1]

def strip(record):
    out = {k: v for k, v in record.items() if k not in DROP}
    subject = record.get("subject")
    if subject:
        out["profile_attr"] = subject_to_attr(subject)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--doc", default=None,
                    help="optional document_id filter (e.g. 942439 for the smoke test)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for gold_path in sorted(args.gold.glob("*.json")):
        gold = json.loads(gold_path.read_text(encoding="utf-8"))
        rules = [strip(r) for r in gold if r.get("is_requirement", True)]
        if args.doc is not None:
            rules = [r for r in rules
                     if (r.get("evidence") or {}).get("document_id") == args.doc]
        out = args.out / gold_path.name
        out.write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{out}: {len(rules)} rules")


if __name__ == "__main__":
    main()