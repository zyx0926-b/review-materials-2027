from __future__ import annotations

from typing import Any


def validate_claims(ledger: list[dict[str, Any]], claims: list[dict[str, Any]]) -> list[str]:
    """Check that retained claims cite immutable ledger records."""
    errors = []
    by_reference = {str(row["reference_id"]): row for row in ledger}
    for claim in claims:
        decision = str(claim.get("decision", ""))
        evidence_ids = [str(value) for value in claim.get("evidence_ids", [])]
        if decision in {"accept", "narrow"} and not evidence_ids:
            errors.append("accepted or narrowed claim has no evidence")
        records = []
        for reference_id in evidence_ids:
            if reference_id not in by_reference:
                errors.append(f"unknown evidence reference: {reference_id}")
            else:
                records.append(by_reference[reference_id])
        if bool(claim.get("longitudinal")):
            posts = {str(row.get("thread_id", "")) for row in records}
            dates = {str(row.get("date", "")) for row in records}
            if len(posts) < 2 or len(dates) < 2:
                errors.append("longitudinal claim lacks two independent dated posts")
        for quote in claim.get("quotes", []):
            reference_id = str(quote.get("reference_id", ""))
            source = by_reference.get(reference_id)
            if source is None:
                continue
            if str(quote.get("text", "")) not in str(source.get("source_text", "")):
                errors.append("claim quote is not a continuous ledger substring")
    return errors
