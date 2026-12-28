"""Stage 1 integration — finding extraction workflow on disk."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from radmatch import constants, io
from radmatch.finding_extraction import extract_findings


def _mock_response(findings: list[dict]) -> str:
    # Stage 1 expects a json_schema-shaped object root with a `findings` key.
    return json.dumps({"findings": findings})


def _extract(references, predictions, client, results_dir=None, **kwargs):
    return extract_findings(
        references,
        predictions,
        llm_extractor="test-model",
        workers=1,
        results_dir=results_dir,
        client_factory=lambda **_kw: client,
        **kwargs,
    )


@pytest.fixture
def mock_client():
    """A MagicMock that emits a single canned finding."""
    sample = [{"text": "Pneumonia in RLL", "clinical_status": "abnormal", "comparison": None, "measurements": []}]
    client = MagicMock()
    client.complete.return_value = _mock_response(sample)
    return client


def test_basic_extraction_writes_findings_per_series(tmp_path, mock_client):
    findings_gt, findings_pred = _extract(
        {"s_001": "Pneumonia in RLL."}, {"s_001": "Pneumonia in RLL."}, mock_client, tmp_path
    )

    written = io.load_json(tmp_path / constants.FINDINGS_GT_DIR / "s_001.json")
    assert written[0]["finding_id"] == "s_001_001"
    assert written[0]["clinical_status"] == "abnormal"
    assert [f["finding_id"] for f in findings_gt["s_001"] + findings_pred["s_001"]] == ["s_001_001"] * 2


def test_extraction_resumes_existing_findings(tmp_path, mock_client):
    """Existing findings on disk are not overwritten; missing ones are extracted."""
    gt_dir = tmp_path / constants.FINDINGS_GT_DIR
    pred_dir = tmp_path / constants.FINDINGS_PRED_DIR
    gt_dir.mkdir()
    pred_dir.mkdir()
    existing = [{"finding_id": "s1_001", "text": "Existing", "clinical_status": "abnormal", "measurements": []}]
    io.save_json(existing, gt_dir / "s1.json")
    io.save_json(existing, pred_dir / "s1.json")

    reports = {"s1": "r1", "s2": "r2"}
    findings_gt, _ = _extract(reports, reports, mock_client, tmp_path)

    assert io.load_json(gt_dir / "s1.json")[0]["text"] == "Existing"
    assert findings_gt["s1"][0]["text"] == "Existing"
    assert (gt_dir / "s2.json").exists()
    # Only the 2 missing reports (s2 gt + s2 pred) hit the LLM
    assert mock_client.complete.call_count == 2


def test_extraction_redoes_only_reports_whose_text_or_indication_changed(tmp_path, mock_client):
    references = {"s1": "gt", "s2": "gt"}
    predictions = {"s1": "pred", "s2": "pred"}
    indications = {}

    def _run() -> int:
        mock_client.complete.reset_mock()
        _extract(references, predictions, mock_client, tmp_path, indications=indications)
        return mock_client.complete.call_count

    assert _run() == 4
    assert _run() == 0
    predictions["s1"] = "another pred"
    assert _run() == 1
    indications["s2"] = "cough"
    assert _run() == 2


def test_credentials_are_only_needed_for_new_reports(tmp_path, mock_client, monkeypatch):
    monkeypatch.delenv("RADMATCH_LOCAL_BASE_URL", raising=False)
    args = {"llm_extractor": "local:judge", "results_dir": tmp_path}
    first = extract_findings({"s1": "a"}, {"s1": "a"}, client_factory=lambda **_kw: mock_client, **args)
    assert extract_findings({"s1": "a"}, {"s1": "a"}, **args) == first
    with pytest.raises(EnvironmentError):
        extract_findings({"s1": "a", "s2": "b"}, {"s1": "a", "s2": "b"}, **args)


def test_extraction_accepts_existing_findings_gt(tmp_path, mock_client):
    """`findings_gt` (pre-extracted) is an alternative to `references`."""
    stored = {"s1": [{"finding_id": "s1_001", "text": "GT finding", "clinical_status": "abnormal", "measurements": []}]}
    findings_gt, _ = _extract(None, {"s1": "pred report"}, mock_client, tmp_path, findings_gt=stored)

    assert findings_gt["s1"][0]["text"] == "GT finding"
    assert io.load_json(tmp_path / constants.FINDINGS_GT_DIR / "s1.json")[0]["text"] == "GT finding"
    assert mock_client.complete.call_count == 1


@pytest.mark.parametrize("bad", [{"findings": []}, ["effusion"], [{"text": "no id"}]])
def test_unusable_stored_findings_fail_the_report(tmp_path, mock_client, bad):
    findings_gt, _ = _extract(None, {"s1": "pred report"}, mock_client, tmp_path, findings_gt={"s1": bad})
    assert findings_gt == {}
    assert [f["series_uuid"] for f in io.load_json(tmp_path / constants.FAILED_REPORTS_FILE)] == ["s1"]


def test_extraction_records_failed_reports(tmp_path, mock_client):
    """LLM failure for one report is logged; others succeed. A rerun that recovers it clears the record."""
    good = mock_client.complete.return_value
    mock_client.complete.side_effect = [RuntimeError("LLM API error"), good, good]
    reports = {"s1": "r1", "s2": "r2"}
    _extract(reports, reports, mock_client, tmp_path)
    failed_path = tmp_path / constants.FAILED_REPORTS_FILE
    assert len(io.load_json(failed_path)) == 1

    mock_client.complete.side_effect = [good, good]
    _extract(reports, reports, mock_client, tmp_path)
    assert not failed_path.exists()


@pytest.mark.parametrize(("n_malformed", "n_failed"), [(2, 0), (3, 1)])
def test_malformed_reply_is_retried(mock_client, n_malformed, n_failed):
    good = mock_client.complete.return_value
    mock_client.complete.side_effect = [good] + ["oops", '{"findings": ["effusion"]}', "{}"][:n_malformed] + [good]
    _, findings_pred = _extract({"s1": "r1"}, {"s1": "r1"}, mock_client)
    assert len(findings_pred) == 1 - n_failed
    assert mock_client.complete.call_count == 4


def test_prediction_without_reference_findings_is_not_extracted(mock_client):
    findings_gt, findings_pred = _extract({"s1": ""}, {"s1": "r1", "s2": "r2"}, mock_client)
    assert findings_gt == findings_pred == {}
    assert mock_client.complete.call_count == 0


def test_extraction_requires_gt_source(mock_client):
    with pytest.raises(ValueError):
        _extract(None, {"s1": "r1"}, mock_client)
