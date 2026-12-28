"""Stage 1 — extraction utilities + finding validation/normalization."""

from __future__ import annotations

import pytest

from radmatch import constants
from radmatch.finding_extraction import extract_utils

# ============================================================================
# extract_findings_list — normalisation + ID generation
# ============================================================================


def test_extract_findings_list_assigns_sequential_ids():
    raw = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    out = extract_utils.extract_findings_list(raw, "abc")
    assert [f["finding_id"] for f in out] == ["abc_001", "abc_002", "abc_003"]


@pytest.mark.parametrize(
    "raw_status, expected",
    [
        pytest.param("abnormal", "abnormal", id="valid-abnormal"),
        pytest.param("normal", "normal", id="valid-normal"),
        pytest.param("kinda_weird", constants.DEFAULT_CLINICAL_STATUS, id="invalid-coerced"),
        pytest.param(None, constants.DEFAULT_CLINICAL_STATUS, id="missing-default"),
    ],
)
def test_extract_findings_list_normalises_status(raw_status, expected):
    raw = [{"text": "x"} if raw_status is None else {"text": "x", "clinical_status": raw_status}]
    out = extract_utils.extract_findings_list(raw, "s")
    assert out[0]["clinical_status"] == expected


@pytest.mark.parametrize(
    "raw_comp, expected",
    [
        pytest.param("improving", "improving", id="valid"),
        pytest.param("invalid_value", None, id="invalid-coerced-none"),
        pytest.param(None, None, id="missing-stays-none"),
    ],
)
def test_extract_findings_list_normalises_comparison(raw_comp, expected):
    raw = [{"text": "x"} if raw_comp is None else {"text": "x", "comparison": raw_comp}]
    out = extract_utils.extract_findings_list(raw, "s")
    assert out[0]["comparison"] == expected


@pytest.mark.parametrize(
    "raw_side, expected",
    [
        pytest.param("left", "left", id="valid"),
        pytest.param(" Bilateral", "bilateral", id="case-and-space"),
        pytest.param("middle", None, id="invalid-coerced-none"),
        pytest.param(None, None, id="missing-stays-none"),
    ],
)
def test_extract_findings_list_keeps_laterality(raw_side, expected):
    raw = [{"text": "x"} if raw_side is None else {"text": "x", "laterality": raw_side}]
    assert extract_utils.extract_findings_list(raw, "s")[0]["laterality"] == expected


def test_extract_findings_list_normalises_measurements():
    raw = [
        {"text": "ok", "measurements": [{"value": "5", "category": "size"}, {"value": "1", "category": "bogus"}]},
        {"text": "wrong-type", "measurements": "not_a_list"},
    ]
    out = extract_utils.extract_findings_list(raw, "s")
    assert out[0]["measurements"][1]["category"] == constants.DEFAULT_MEASUREMENT_CATEGORY
    assert out[1]["measurements"] == []


@pytest.mark.parametrize(
    "raw_unit, expected",
    [("mL", "ml"), ("cm3", "ml"), ("minutes", "minutes"), ("Centimeters", "cm"), ("%", "pct"), ("mm", "mm")],
)
def test_extract_findings_list_normalises_units_by_exact_match(raw_unit, expected):
    raw = [{"text": "ok", "measurements": [{"value": 5, "unit": raw_unit, "category": "size"}]}]
    assert extract_utils.extract_findings_list(raw, "s")[0]["measurements"][0]["unit"] == expected


# ============================================================================
# validate_and_normalize_finding
# ============================================================================


def _base_finding(**overrides) -> dict:
    finding = {
        "finding_id": "x_1",
        "text": "Test finding.",
        "clinical_status": "abnormal",
        "clinical_significance": "urgent",
        "comparison": None,
        "measurements": [],
    }
    finding.update(overrides)
    return finding


def test_validate_passes_through_valid_finding():
    out = extract_utils.validate_and_normalize_finding(_base_finding())
    assert out["clinical_significance"] == "urgent"
    assert out["clinical_status"] == "abnormal"


@pytest.mark.parametrize(
    "field, bad_value, default_const",
    [
        pytest.param("clinical_significance", "super_critical", constants.DEFAULT_CLINICAL_SIGNIFICANCE, id="sig"),
        pytest.param("clinical_status", "kinda_weird", constants.DEFAULT_CLINICAL_STATUS, id="status"),
    ],
)
def test_validate_invalid_enum_coerces_to_default_with_warning(field, bad_value, default_const, caplog):
    finding = _base_finding(**{field: bad_value})
    with caplog.at_level("WARNING", logger="radmatch.finding_extraction.extract_utils"):
        out = extract_utils.validate_and_normalize_finding(finding)
    assert out[field] == default_const
    assert any(bad_value in rec.message for rec in caplog.records)


def test_validate_invalid_comparison_coerces_to_none():
    out = extract_utils.validate_and_normalize_finding(_base_finding(comparison="kinda_better"))
    assert out["comparison"] is None


def test_validate_does_not_mutate_input():
    original = _base_finding()
    del original["clinical_significance"]
    snapshot = dict(original)
    extract_utils.validate_and_normalize_finding(original)
    assert original == snapshot


def test_validate_preserves_status_significance_orthogonality():
    """Normal + critical is a valid combination (rule-out scenario)."""
    finding = _base_finding(clinical_status="normal", clinical_significance="critical")
    out = extract_utils.validate_and_normalize_finding(finding)
    assert out["clinical_status"] == "normal"
    assert out["clinical_significance"] == "critical"
