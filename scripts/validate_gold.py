#!/usr/bin/env python3
"""Validate gold-set JSON files against the project schema.

Usage:
    python scripts/validate_gold.py data/gold/*.json
    python scripts/validate_gold.py data/gold/942439_gold.json --strict

Exit 0 if all files pass; exit 1 if any record fails (with per-record reasons).
"""
import json
import sys
from pathlib import Path
from typing import Annotated, Literal, Optional, Union

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
    ValidationError,
    ConfigDict,
)

RequirementType = Literal["boolean", "numeric", "date", "membership", "document"]
Comparator = Literal[
    "equals", "not_equals", "in", "not_in", "contains",
    "lte", "gte", "<", "<=", ">", ">=",
    "between", "before", "after",
]
EpistemicStatus = Literal["known", "unknown", "ambiguous"]
NegativeReason = Literal[
    "procedural_obligation_on_issuing_body_not_applicant",
    "legal_basis_citation",
    "recital_or_analysis",
    "publication_mechanic",
    "budgetary_mechanic_not_applicant_condition",
    "governance_body_composition",
    "termination_and_liquidation_mechanic",
    "jurisdiction_and_nature_clause",
    "form_template",
    "interadministration_financial_commitment_not_beneficiary_condition",
    "referenced_external_instrument",
]


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    document_id: str
    section: Optional[str] = None
    quote: Optional[str] = None
    span_start: Optional[int] = Field(default=None, ge=0)
    span_end: Optional[int] = Field(default=None, ge=0)

    @model_validator(mode="after")
    def spans_consistent(self):
        if (self.span_start is None) != (self.span_end is None):
            raise ValueError("span_start and span_end must be both set or both null")
        if self.span_start is not None and self.span_end is not None:
            if self.span_end < self.span_start:
                raise ValueError(f"span_end {self.span_end} < span_start {self.span_start}")
            if self.quote is None:
                raise ValueError("spans set but quote is null")
            if self.span_end - self.span_start != len(self.quote):
                raise ValueError(
                    f"span length {self.span_end - self.span_start} != quote length {len(self.quote)} "
                    f"(quote may have been edited after spans were filled; re-run find_span.py)"
                )
        return self


class Requirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement_id: str
    is_requirement: bool
    negative_reason: Optional[NegativeReason] = None
    epistemic_status: Optional[EpistemicStatus] = None
    task: Optional[str] = None
    type: Optional[RequirementType] = None
    subject: Optional[str] = None
    comparator: Optional[Comparator] = None

    # value can be: bool, number, string (date), dict (range/computation), list, or null
    value: Optional[Union[bool, int, float, str, dict, list]] = None
    unit: Optional[str] = None
    computation: Optional[dict] = None
    constraint: Optional[dict] = None
    catch_all: Optional[str] = None

    applicability: Optional[str] = None
    jurisdiction: Optional[str] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    exceptions: list = Field(default_factory=list)
    evidence: Evidence
    notes: Optional[str] = None

    # --- cross-field rules ---

    @model_validator(mode="after")
    def id_prefix_matches_is_requirement(self):
        has_neg = self.requirement_id.startswith("NEG-")
        if has_neg and self.is_requirement is not False:
            raise ValueError(
                f"NEG- prefix requires is_requirement=false (got {self.is_requirement})"
            )
        if not has_neg and self.is_requirement is False:
            raise ValueError(
                "is_requirement=false requires NEG- prefix on requirement_id"
            )
        return self

    @model_validator(mode="after")
    def negative_coupling(self):
        if self.is_requirement:
            if self.negative_reason is not None:
                raise ValueError("is_requirement=true must have negative_reason=null")
            if self.epistemic_status is None:
                raise ValueError("is_requirement=true must have epistemic_status set")
            if self.type is None:
                raise ValueError("is_requirement=true must have type set")
            if self.subject is None:
                raise ValueError("is_requirement=true must have subject set")
        else:
            if self.negative_reason is None:
                raise ValueError("is_requirement=false must have negative_reason set")
            if self.epistemic_status is not None:
                raise ValueError(
                    "is_requirement=false must have epistemic_status=null "
                    "(compliance is evaluator-side, gold has no status for non-requirements)"
                )
        return self

    @model_validator(mode="after")
    def type_value_coherence(self):
        """Enforce that value's Python type matches the declared type."""
        if not self.is_requirement:
            return self
        t, v = self.type, self.value
        if t == "boolean":
            if v is not None and not isinstance(v, bool):
                raise ValueError(f"type=boolean expects value true/false/null, got {type(v).__name__}")
        elif t == "numeric":
            if v is not None and not isinstance(v, (int, float)):
                raise ValueError(
                    f"type=numeric expects a number or null, got {type(v).__name__}; "
                    f"for prose constraints use value=null + constraint block"
                )
            if v is None and self.constraint is None:
                raise ValueError("type=numeric with value=null requires a constraint block")
        elif t == "date":
            if v is not None and not (
                isinstance(v, str) or (isinstance(v, dict) and "from" in v and "to" in v)
            ):
                raise ValueError(
                    "type=date expects an ISO string, a {from,to} dict, or null"
                )
            if v is None and self.computation is None and self.constraint is None:
                # null date is acceptable when applicability/notes explain why
                pass
        elif t == "membership":
            if v is not None and not isinstance(v, list):
                raise ValueError(f"type=membership expects a list, got {type(v).__name__}")
            if self.comparator is None:
                raise ValueError("type=membership requires comparator (in/not_in/contains)")
        elif t == "document":
            if v is not None and not isinstance(v, list):
                raise ValueError(f"type=document expects a list of doc category ids, got {type(v).__name__}")
            if self.comparator not in ("contains", "not_in"):
                raise ValueError("type=document requires comparator in {'contains','not_in'}")
        return self

    @model_validator(mode="after")
    def non_requirement_minimal(self):
        """Non-requirements shouldn't carry requirement-shaped machinery."""
        if self.is_requirement:
            return self
        # allow type/subject etc to be set for diagnostic purposes (the record
        # describes what the distractor text LOOKS like), but forbid value
        # machinery that would suggest it's checkable.
        if self.epistemic_status is not None:
            raise ValueError("non-requirement must not have epistemic_status")
        return self


class GoldFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list  # loaded as list from file


def load_and_validate(path: Path) -> tuple[list[Requirement], list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return [], [f"{path}: top-level JSON is not a list"]
    ok, errors = [], []
    seen_ids = set()
    for i, r in enumerate(raw):
        rid = r.get("requirement_id", f"<record {i}>")
        if rid in seen_ids:
            errors.append(f"{path} :: {rid}: duplicate requirement_id")
            continue
        seen_ids.add(rid)
        try:
            ok.append(Requirement.model_validate(r))
        except ValidationError as e:
            for err in e.errors():
                loc = ".".join(str(x) for x in err["loc"])
                errors.append(f"{path} :: {rid} :: {loc}: {err['msg']}")
    return ok, errors


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        sys.exit(1)
    all_errors = []
    for p in args:
        path = Path(p)
        recs, errs = load_and_validate(path)
        status = "OK " if not errs else "ERR"
        print(f"[{status}] {path}  ({len(recs)} valid, {len(errs)} errors)")
        for e in errs:
            print(f"       {e}")
        all_errors.extend(errs)
    if all_errors:
        print(f"\n{len(all_errors)} error(s) across {len(args)} file(s)")
        sys.exit(1)
    print(f"\nAll {len(args)} file(s) pass.")


if __name__ == "__main__":
    main()