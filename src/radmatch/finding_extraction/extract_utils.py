"""Utility functions for finding extraction."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from radmatch import constants, io

logger = logging.getLogger(__name__)


# ============================================================================
# Measurement Parsing Utilities
# ============================================================================


def _normalize_unit(unit_str: str) -> str | None:
    """Lower-cased unit, spelled-out and symbol forms mapped by exact match to their canonical unit."""
    if unit_str is None:
        return None
    if not isinstance(unit_str, str):
        unit_str = str(unit_str).strip()
    if not unit_str:
        return None

    unit_lower = unit_str.lower().strip()
    if not unit_lower:
        return None

    return constants.MEASUREMENT_UNIT_ALIASES.get(unit_lower, unit_lower)


# ============================================================================
# Finding Normalisation
# ============================================================================


def validate_and_normalize_finding(finding: dict) -> dict:
    """Copy of `finding` with its enum fields validated.

    `clinical_status` and `clinical_significance` fall back to their defaults;
    invalid non-null `comparison` becomes None. The three stay independent — a
    `normal + critical` rule-out is left alone. Everything else passes through, and
    the input is never mutated.

    Applied both to fresh LLM output (the response schemas are not strict) and to
    findings loaded from disk (`--findings-gt`, hand-edited annotations).
    """
    out = dict(finding)
    label = out.get("finding_id") or (out.get("text") or "")[:40]

    status = out.get("clinical_status")
    if status is None:
        logger.warning(
            "finding %r missing clinical_status; filling with default %r", label, constants.DEFAULT_CLINICAL_STATUS
        )
        out["clinical_status"] = constants.DEFAULT_CLINICAL_STATUS
    elif not isinstance(status, str) or status not in constants.CLINICAL_STATUS_VALUES:
        logger.warning(
            "finding %r has invalid clinical_status %r; falling back to default %r",
            label,
            status,
            constants.DEFAULT_CLINICAL_STATUS,
        )
        out["clinical_status"] = constants.DEFAULT_CLINICAL_STATUS

    sig = out.get("clinical_significance")
    if sig is None:
        logger.warning(
            "finding %r missing clinical_significance; filling with default %r",
            label,
            constants.DEFAULT_CLINICAL_SIGNIFICANCE,
        )
        out["clinical_significance"] = constants.DEFAULT_CLINICAL_SIGNIFICANCE
    elif not isinstance(sig, str) or sig not in constants.CLINICAL_SIGNIFICANCE_VALUES:
        logger.warning(
            "finding %r has invalid clinical_significance %r; falling back to default %r",
            label,
            sig,
            constants.DEFAULT_CLINICAL_SIGNIFICANCE,
        )
        out["clinical_significance"] = constants.DEFAULT_CLINICAL_SIGNIFICANCE

    comparison = out.get("comparison")
    if comparison is not None and (not isinstance(comparison, str) or comparison not in constants.COMPARISON_VALUES):
        logger.warning("finding %r has invalid comparison %r; falling back to None", label, comparison)
        out["comparison"] = None

    laterality = out.get("laterality")
    if isinstance(laterality, str):
        laterality = out["laterality"] = laterality.strip().lower() or None
    if laterality is not None and (not isinstance(laterality, str) or laterality not in constants.LATERALITY_VALUES):
        logger.warning("finding %r has invalid laterality %r; falling back to None", label, laterality)
        out["laterality"] = None

    return out


EXTRACTED_FINDING_FIELDS = (
    "text",
    "clinical_status",
    "clinical_significance",
    "laterality",
    "comparison",
    "measurements",
)


def project_to_canonical_finding(finding: dict[str, object], with_id: bool = True) -> dict[str, object]:
    """Validate + normalize, then keep `finding_id` and the six fields Stage 1 extracts
    (only the six with `with_id=False`: the few-shot answers of the Stage 1 prompt)."""
    normalized = validate_and_normalize_finding(finding)
    defaults = {"text": "", "measurements": []}
    fields = ("finding_id", *EXTRACTED_FINDING_FIELDS) if with_id else EXTRACTED_FINDING_FIELDS
    return {k: normalized.get(k, defaults.get(k)) for k in fields}


# ============================================================================
# Finding Extraction Functions
# ============================================================================


def extract_findings_list(
    findings_raw: list[dict[str, object]],
    series_uuid: str,
) -> list[dict[str, object]]:
    """Extract and normalize findings from LLM response list."""
    findings_list = []
    for i, finding in enumerate(findings_raw, 1):
        # Normalize measurements
        measurements = []
        measurements_raw = finding.get("measurements", [])
        if isinstance(measurements_raw, list):
            for m in measurements_raw:
                if not isinstance(m, dict) or "value" not in m or "category" not in m:
                    continue

                # Normalize category
                category = str(m["category"])
                normalized_category = (
                    category
                    if category in constants.MEASUREMENT_CATEGORY_VALUES
                    else constants.DEFAULT_MEASUREMENT_CATEGORY
                )

                # Coerce numeric strings, drop anything else — rare schema drift.
                value_raw = m.get("value")
                try:
                    if isinstance(value_raw, (int, float)):
                        numeric_value = value_raw
                    else:
                        value_str = str(value_raw).strip()
                        numeric_value = float(value_str) if "." in value_str else int(value_str)
                except (ValueError, TypeError):
                    logger.warning("Skipping measurement with invalid value %r", value_raw)
                    continue

                unit_raw = m.get("unit")
                normalized_unit = _normalize_unit(unit_raw) if unit_raw else None

                measurements.append({"value": numeric_value, "unit": normalized_unit, "category": normalized_category})

        normalized = validate_and_normalize_finding(
            {
                "finding_id": f"{series_uuid}_{i:03d}",
                "text": finding.get("text", ""),
                "clinical_status": finding.get("clinical_status"),
                "clinical_significance": finding.get("clinical_significance"),
                "laterality": finding.get("laterality"),
                "comparison": finding.get("comparison"),
                "measurements": measurements,
            }
        )
        findings_list.append(normalized)

    return findings_list


def load_findings(findings_dir: Path) -> dict[str, list[dict[str, object]]]:
    """Read a directory of `<series_uuid>.json` findings, each validated + normalized, without the unreadable files."""
    return {
        series_uuid: [validate_and_normalize_finding(f) for f in findings]
        for series_uuid, findings in io.load_json_dir(findings_dir).items()
    }
