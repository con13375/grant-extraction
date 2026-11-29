#!/usr/bin/env python3
"""Validate corpus manifests.

Usage:
    python scripts/validate_manifest.py data/manifests/
    python scripts/validate_manifest.py data/manifests/ --strict
    python scripts/validate_manifest.py data/manifests/ --strict --check-files

The input may be:
  - a directory containing one or more .json files, each of which is
    a single manifest entry, a {"documents": [...]} wrapper, or a JSON
    list of entries;
  - a single JSON file with any of the same shapes.

Each entry must satisfy ManifestEntry (below). --strict additionally
requires publication_date, effective_from, effective_to, jurisdiction,
and extractor on every entry. --check-files verifies that source_path
exists and its sha256 matches the recorded value.

Exit 0 if all entries pass; exit 1 if any fail.
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
    ValidationError,
)

Role = Literal["primary", "transfer_negative_set", "auxiliary"]
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ManifestEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bdns_id: Annotated[str, Field(min_length=1)]
    title: Optional[str] = None
    issuer: Annotated[str, Field(min_length=1)]
    source_url: Optional[str] = None
    document_url: Optional[str] = None
    retrieved_at: Annotated[str, Field(min_length=10)]  # ISO 8601 timestamp or date
    publication_date: Optional[str] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None
    sha256: Annotated[str, Field(min_length=64, max_length=64)]
    num_pages: Annotated[int, Field(gt=0)]
    licence: Optional[str] = None
    notes: Optional[str] = None

    # Fields the checker needs but that aren't in the current files:
    source_path: Optional[str] = None
    jurisdiction: Optional[str] = None
    publication_venue: Optional[str] = None
    role: Role = "primary"
    extractor: Optional[str] = None
    normalization: Optional[str] = "none"

    @field_validator("sha256")
    @classmethod
    def sha256_is_hex(cls, v: str) -> str:
        v = v.lower()
        if not SHA256_RE.match(v):
            raise ValueError("sha256 must be 64 lowercase hex characters")
        return v

    @field_validator("retrieved_at")
    @classmethod
    def retrieved_is_timestamp_or_date(cls, v: str) -> str:
        # accept 2026-11-11T10:30:00Z, 2026-11-11T10:30:00+00:00, or 2026-11-11
        s = v.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        for parser in (datetime.fromisoformat, date.fromisoformat):
            try:
                parser(s)
                return v
            except ValueError:
                continue
        raise ValueError("retrieved_at must be ISO 8601 date or datetime")

    @field_validator("publication_date", "effective_from", "effective_to")
    @classmethod
    def iso_date_or_none(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        if not DATE_RE.match(v):
            raise ValueError("must be ISO date YYYY-MM-DD")
        try:
            date.fromisoformat(v)
        except ValueError as e:
            raise ValueError(f"invalid date: {e}")
        return v

    @field_validator("jurisdiction")
    @classmethod
    def jurisdiction_shape(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        parts = v.split("-")
        if len(parts) < 1 or parts[0] != "ES":
            raise ValueError(f"jurisdiction {v!r} should start with 'ES'")
        if len(parts) > 3:
            raise ValueError(f"jurisdiction {v!r} has too many components")
        return v

    @model_validator(mode="after")
    def effective_range_order(self):
        if self.effective_from and self.effective_to:
            if self.effective_from > self.effective_to:
                raise ValueError(
                    f"effective_from {self.effective_from} > effective_to {self.effective_to}"
                )
        return self

    @model_validator(mode="after")
    def role_specific(self):
        if self.role == "transfer_negative_set":
            if not (self.notes and self.notes.strip()):
                raise ValueError(
                    "role=transfer_negative_set requires notes explaining what it transfers"
                )
        return self


def _entries_from_obj(obj, origin: str):
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        if isinstance(obj.get("documents"), list):
            return obj["documents"]
        if "bdns_id" in obj:
            return [obj]
    raise ValueError(
        f"{origin}: not a manifest entry (no 'bdns_id'), a list of entries, "
        f"or a {{'documents': [...]}} wrapper"
    )


def load_manifest(path: Path) -> list[dict]:
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        if not files:
            raise ValueError(f"{path}: directory contains no *.json files")
        entries = []
        for p in files:
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}: invalid JSON: {e}")
            entries.extend(_entries_from_obj(obj, str(p)))
        return entries
    obj = json.loads(path.read_text(encoding="utf-8"))
    return _entries_from_obj(obj, str(path))


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(
        description="Validate corpus manifests (folder or single file)."
    )
    ap.add_argument("manifest", type=Path,
                    help="directory of manifest *.json files, or a single manifest file")
    ap.add_argument("--strict", action="store_true",
                    help="require source_path, publication_date, effective_from, "
                         "effective_to, jurisdiction, extractor on every entry")
    ap.add_argument("--check-files", action="store_true",
                    help="verify source_path exists and sha256 matches")
    args = ap.parse_args()

    try:
        entries = load_manifest(args.manifest)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    errors = []
    valid = []
    seen_ids: dict[str, str] = {}

    for i, raw in enumerate(entries):
        bid = raw.get("bdns_id", f"<entry {i}>") if isinstance(raw, dict) else f"<entry {i}>"

        if bid in seen_ids:
            errors.append(f"{bid}: duplicate bdns_id")
            continue
        seen_ids[bid] = str(args.manifest)

        try:
            entry = ManifestEntry.model_validate(raw)
        except ValidationError as e:
            for err in e.errors():
                loc = ".".join(str(x) for x in err["loc"])
                errors.append(f"{bid} :: {loc}: {err['msg']}")
            continue

        if args.strict:
            required_in_strict = (
                "source_path", "publication_date", "effective_from",
                "effective_to", "jurisdiction", "extractor",
            )
            for f in required_in_strict:
                if getattr(entry, f) is None:
                    errors.append(f"{bid} :: {f}: required in --strict mode")

        if args.check_files:
            if entry.source_path is None:
                errors.append(f"{bid} :: source_path: required for --check-files")
            else:
                p = Path(entry.source_path)
                if not p.exists():
                    errors.append(f"{bid} :: source_path: file does not exist ({p})")
                else:
                    actual = compute_sha256(p)
                    if actual != entry.sha256:
                        errors.append(
                            f"{bid} :: sha256: recorded {entry.sha256[:16]}... "
                            f"!= computed {actual[:16]}..."
                        )

        valid.append(entry)

    if errors:
        print(f"{len(errors)} error(s) in {args.manifest}")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)

    print(f"OK: {len(valid)} entries in {args.manifest}")

    by_role: dict[str, int] = {}
    for e in valid:
        by_role[e.role] = by_role.get(e.role, 0) + 1
    print("by role: " + ", ".join(f"{r}={n}" for r, n in sorted(by_role.items())))


if __name__ == "__main__":
    main()