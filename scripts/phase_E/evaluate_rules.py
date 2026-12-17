#!/usr/bin/env python3
"""Deterministic three-valued rule evaluator.

evaluate_rule(rule, profile) -> "satisfied" | "not_satisfied"
                                | "cannot_determine" | "not_a_condition"

overall_verdict(per_rule) -> "eligible" | "ineligible" | "needs_info"
"""
from typing import Optional

PROFILE_NAMESPACES = ("applicant.", "household.", "beneficiary.")

SATISFIED = "satisfied"
NOT_SATISFIED = "not_satisfied"
CANNOT_DETERMINE = "cannot_determine"
NOT_A_CONDITION = "not_a_condition"


def _is_profile_condition(rule) -> bool:
    subject = rule.get("subject") or ""
    return any(subject.startswith(ns) for ns in PROFILE_NAMESPACES)


def evaluate_rule(rule, profile):
    """Three-valued evaluation of one rule against one profile."""
    if rule.get("is_requirement") is False:
        return NOT_A_CONDITION
    if not _is_profile_condition(rule):
        return NOT_A_CONDITION

    t = rule.get("type")
    c = rule.get("comparator")
    v = rule.get("value")
    attr = rule.get("profile_attr") or (
        (rule.get("subject") or "").rsplit(".", 1)[-1] or None
    )
    got = profile.get(attr) if attr else None

    if t == "boolean":
        if got is None or v is None:
            return CANNOT_DETERMINE
        return SATISFIED if bool(got) == bool(v) else NOT_SATISFIED

    if t == "numeric":
        if got is None or v is None:
            return CANNOT_DETERMINE
        try:
            got_f, v_f = float(got), float(v)
        except (TypeError, ValueError):
            return CANNOT_DETERMINE
        if c == "<=":
            return SATISFIED if got_f <= v_f else NOT_SATISFIED
        if c == ">=":
            return SATISFIED if got_f >= v_f else NOT_SATISFIED
        if c == "equals":
            return SATISFIED if got_f == v_f else NOT_SATISFIED
        return CANNOT_DETERMINE

    if t == "date":
        # a date range on the call, not a predicate on the applicant
        return NOT_A_CONDITION

    if t == "membership":
        if got is None or v is None:
            return CANNOT_DETERMINE
        if c == "in":
            return SATISFIED if got in v else NOT_SATISFIED
        if c == "not_in":
            return SATISFIED if got not in v else NOT_SATISFIED
        return CANNOT_DETERMINE

    return CANNOT_DETERMINE


def overall_verdict(per_rule) -> str:
    """Combine per-rule outcomes into an overall verdict.

    Any not_satisfied on a condition -> ineligible.
    Else any cannot_determine on a condition -> needs_info.
    Else -> eligible.
    not_a_condition rules are excluded from the combination.
    """
    outcomes = [r["outcome"] for r in per_rule
                if r["outcome"] != NOT_A_CONDITION]
    if any(o == NOT_SATISFIED for o in outcomes):
        return "ineligible"
    if any(o == CANNOT_DETERMINE for o in outcomes):
        return "needs_info"
    return "eligible"