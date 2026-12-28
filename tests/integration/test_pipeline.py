"""Stage 2 + Stage 3 integration — pipeline behaviour on synthetic pairs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from radmatch import constants
from radmatch.finding_extraction.extract_utils import load_findings, validate_and_normalize_finding
from radmatch.finding_extraction.inference import _stamp_findings_dir
from radmatch.matching import inference as matching_inference
from radmatch.matching.inference import match_dataset, match_findings
from radmatch.scoring import text_errors
from radmatch.scoring.score import (
    _fingerprint_matched_findings,
    _stage3b_config,
    score_dataset,
    score_pair,
    summarize_dataset,
)

if TYPE_CHECKING:
    from pathlib import Path


def _match(p: str, g: str) -> dict:
    return {"pred_id": p, "gt_id": g, "reasoning": "same"}


def _write(path: Path, findings: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(findings), encoding="utf-8")


def _run_pair(findings_gt, findings_pred, series_uuid, client, output_dir=None):
    """Test helper: chain Stage 2 + Stage 3 for one pair."""
    gt_norm = [validate_and_normalize_finding(f) for f in findings_gt]
    pred_norm = [validate_and_normalize_finding(f) for f in findings_pred]
    matching_output = match_findings(pred_norm, gt_norm, series_uuid, client)
    return score_pair(
        matching_output=matching_output,
        findings_gt=findings_gt,
        findings_pred=findings_pred,
        series_uuid=series_uuid,
        client=client,
        output_dir=output_dir,
    )


def _match_dataset(gt_dir, pred_dir, out_dir, client):
    return match_dataset(
        load_findings(gt_dir),
        load_findings(pred_dir),
        llm_judge="fake",
        workers=1,
        results_dir=out_dir,
        client_factory=lambda *_a, **_kw: client,
    )


def _run_dataset(gt_dir, pred_dir, out_dir, client):
    findings_gt, findings_pred = load_findings(gt_dir), load_findings(pred_dir)
    scored = score_dataset(
        findings_gt,
        findings_pred,
        _match_dataset(gt_dir, pred_dir, out_dir, client),
        llm_judge="fake",
        workers=1,
        results_dir=out_dir,
        client_factory=lambda *_a, **_kw: client,
    )
    return summarize_dataset(scored, findings_pred, llm_judge="fake", results_dir=out_dir)


# ============================================================================
# Per-pair behaviour (MUC categories + INC skip)
# ============================================================================


def test_two_cor_pairs(fake_client, ok, make_finding):
    gt = [make_finding("gt_1", clinical_significance="critical"), make_finding("gt_2")]
    pred = [make_finding("p_1", clinical_significance="critical"), make_finding("p_2")]
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1"), _match("p_2", "gt_2")], "unmatched_pred": [], "unmatched_gt": []}),
        ok({"errors_per_pair": [{"pair_id": 1, "errors": []}, {"pair_id": 2, "errors": []}]}),
    )
    out = _run_pair(gt, pred, "s_cor", client)
    assert [r["muc_category"] for r in out["muc_records"]] == ["COR", "COR"]


def test_status_inversion_is_not_sent_to_stage_3b(fake_client, ok, make_finding):
    """The Stage 3a status inversion makes the pair INC; the rules leave the judge nothing to grade on it."""
    gt = [make_finding("gt_1", clinical_status="abnormal", clinical_significance="critical", text="Pneumothorax")]
    pred = [make_finding("p_1", clinical_status="normal", clinical_significance="critical", text="No pneumothorax")]
    client = fake_client(ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}))

    out = _run_pair(gt, pred, "s_inc", client)
    record = out["muc_records"][0]
    assert record["muc_category"] == "INC"
    assert len(client.calls) == 1  # Stage 2 only
    assert record["text_errors"] == []


def test_par_with_major_error_internally_PAR(fake_client, ok, make_finding):
    """Internal classification is PAR until the summary reclassifies it."""
    gt = [make_finding("gt_1", clinical_significance="critical", text="right upper lobe nodule")]
    pred = [make_finding("p_1", clinical_significance="critical", text="right lower lobe nodule")]
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),
        ok(
            {
                "errors_per_pair": [
                    {
                        "pair_id": 1,
                        "errors": [{"dimension": "location", "severity": "major", "reasoning": "upper vs lower lobe"}],
                    }
                ]
            }
        ),
    )
    out = _run_pair(gt, pred, "s_par", client)
    assert out["muc_records"][0]["muc_category"] == "PAR"
    # Major attribute error → reclassifies to INC in the effective taxonomy
    from radmatch.scoring import metrics as _m

    assert _m.reclassify_to_effective_category(out["muc_records"][0]) == "INC"


def test_par_with_only_minor_errors_keeps_PAR(fake_client, ok, make_finding):
    """A PAR with no major attribute errors keeps the PAR label in the output."""
    gt = [make_finding("gt_1", clinical_significance="critical", text="lesion")]
    pred = [make_finding("p_1", clinical_significance="critical", text="small lesion")]
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),
        ok(
            {
                "errors_per_pair": [
                    {"pair_id": 1, "errors": [{"dimension": "location", "severity": "minor", "reasoning": "imprecise"}]}
                ]
            }
        ),
    )
    out = _run_pair(gt, pred, "s_par_minor", client)
    assert out["muc_records"][0]["muc_category"] == "PAR"
    from radmatch.scoring import metrics as _m

    assert _m.reclassify_to_effective_category(out["muc_records"][0]) == "PAR"


def test_unmatched_findings_go_to_spu_and_mis(fake_client, ok, make_finding):
    gt = [make_finding("gt_1", clinical_significance="critical")]
    pred = [make_finding("p_1", clinical_significance="notable")]
    client = fake_client(ok({"matches": [], "unmatched_pred": ["p_1"], "unmatched_gt": ["gt_1"]}))
    out = _run_pair(gt, pred, "s", client)
    assert out["muc_records"] == []
    assert [f["finding_id"] for f in out["unmatched_pred"]] == ["p_1"]
    assert [f["finding_id"] for f in out["unmatched_gt"]] == ["gt_1"]


# ============================================================================
# Dataset-level — 5-pair coverage of all MUC categories
# ============================================================================


def test_dataset_five_pairs_one_per_muc_category(tmp_path, fake_client, ok, make_finding):
    """Verifies the dataset aggregator's MUC counts and safety recall numerators."""
    gt_dir = tmp_path / "findings_gt"
    pred_dir = tmp_path / "findings_pred"
    out_dir = tmp_path / "out"

    _write(gt_dir / "s1.json", [make_finding("gt_1", clinical_significance="urgent")])
    _write(pred_dir / "s1.json", [make_finding("p_1", clinical_significance="urgent")])
    _write(gt_dir / "s2.json", [make_finding("gt_1", clinical_significance="critical", text="left lobe pneumonia")])
    _write(pred_dir / "s2.json", [make_finding("p_1", clinical_significance="critical", text="right lobe pneumonia")])
    _write(
        gt_dir / "s3.json",
        [make_finding("gt_1", clinical_status="abnormal", clinical_significance="critical", text="Pneumothorax")],
    )
    _write(
        pred_dir / "s3.json",
        [make_finding("p_1", clinical_status="normal", clinical_significance="critical", text="No pneumothorax")],
    )
    _write(gt_dir / "s4.json", [make_finding("gt_1", clinical_significance="notable")])
    _write(pred_dir / "s4.json", [])
    _write(gt_dir / "s5.json", [])
    _write(pred_dir / "s5.json", [make_finding("p_1", clinical_significance="routine")])

    # Sorted-series order:
    # match_dataset → s1, s2, s3 matching calls (s4/s5 trivial-branch, no LLM call)
    # score_dataset → s1, s2, s3 attr calls (s3 INC still gets Stage 3b; s4/s5 no matches)
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),  # s1
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),  # s2
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),  # s3
        ok({"errors_per_pair": [{"pair_id": 1, "errors": []}]}),  # s1 attr
        ok(
            {
                "errors_per_pair": [
                    {"pair_id": 1, "errors": [{"dimension": "location", "severity": "major", "reasoning": "..."}]}
                ]
            }
        ),  # s2 attr
        ok({"errors_per_pair": [{"pair_id": 1, "errors": []}]}),  # s3 attr (INC pair — recorded for diagnostics)
    )

    summary = _run_dataset(gt_dir, pred_dir, out_dir, client)

    # PAR (s2, major location error on critical GT) reclassifies to INC.
    # Effective counts: 1 COR (s1), 0 PAR, 2 INC (s2 reclassified + s3 original),
    # 1 MIS (s4), 1 SPU (s5).
    assert summary["muc_counts"] == {"COR": 1, "PAR": 0, "INC": 2, "MIS": 1, "SPU": 1}
    tiers = summary["tiers"]
    assert set(tiers) == set(constants.ERROR_TIERS)
    # Triage pool (critical+urgent) GT here: s1 (urgent, COR) + s2 (critical, reclassified INC)
    # + s3 (critical, INC) = 3. Hits (effective COR or PAR) = 1 (s1) → recall = 1/3.
    assert tiers["triage"]["recall"] == pytest.approx(1 / 3)
    # Significant errors: s2 reclassified INC (critical) + s3 INC (critical) + s4 MIS (notable) = 3,
    # all on the reference side (s5 SPU is routine, dropped): sER = sFN + sFP = 3 + 0.
    significant = tiers["significant"]
    assert (significant["errors_total"], significant["fn_total"], significant["fp_total"]) == (3, 3, 0)
    assert (significant["fn_mis_total"], significant["fn_inc_total"]) == (1, 2)
    assert significant["errors_per_report"] == pytest.approx(3 / 5)
    assert significant["fn_per_report"] + significant["fp_per_report"] == pytest.approx(3 / 5)
    # Triage drops the notable MIS: tER = tFN = 2.
    assert (tiers["triage"]["errors_total"], tiers["triage"]["fn_total"]) == (2, 2)
    assert (out_dir / "metrics_summary.json").exists()


# ============================================================================
# Adversarial gaming check — a template predictor must NOT score well
# ============================================================================


def test_template_predictor_fails_safety_gate(tmp_path, fake_client, ok, make_finding):
    """A predictor that emits only routine normals must score badly on critical recall."""
    gt_dir = tmp_path / "findings_gt"
    pred_dir = tmp_path / "findings_pred"
    out_dir = tmp_path / "out"

    for i in range(5):
        _write(
            gt_dir / f"s{i}.json",
            [
                make_finding(f"g{i}_crit", clinical_significance="critical", text="Pneumothorax"),
                make_finding(f"g{i}_rout", clinical_status="normal", clinical_significance="routine"),
            ],
        )
        _write(
            pred_dir / f"s{i}.json",
            [
                make_finding(
                    f"p{i}_norm", clinical_status="normal", clinical_significance="routine", comparison="stable"
                ),
                make_finding(f"p{i}_anat", clinical_status="normal", clinical_significance="routine"),
            ],
        )

    client = fake_client(
        *[
            ok(
                {
                    "matches": [],
                    "unmatched_pred": [f"p{i}_norm", f"p{i}_anat"],
                    "unmatched_gt": [f"g{i}_crit", f"g{i}_rout"],
                }
            )
            for i in range(5)
        ]
    )

    summary = _run_dataset(gt_dir, pred_dir, out_dir, client)
    # 5 reports × (1 critical MIS + 0 significant SPU since pred is routine) = 5 significant errors
    # Routine pred SPUs don't count; routine GT MISes don't count. Critical GT MIS counts.
    assert summary["tiers"]["significant"]["errors_per_report"] >= 1.0
    assert summary["tiers"]["triage"]["recall"] < 0.2


# ============================================================================
# Failure tolerance + resume
# ============================================================================


def test_stage_3b_failure_surfaces(fake_client, ok, make_finding):
    """A Stage 3b LLM failure must surface so the report is recorded as failed. Degrading to
    empty text errors is indistinguishable from a clean pair and is cached as such."""
    gt = [make_finding("gt_1", clinical_significance="critical", text="right upper lobe nodule")]
    pred = [make_finding("p_1", clinical_significance="critical", text="right lower lobe nodule")]
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),
        RuntimeError("Stage 3b LLM call failed"),
    )
    with pytest.raises(RuntimeError):
        _run_pair(gt, pred, "s", client)


@pytest.mark.parametrize(
    "malformed_payload",
    [
        pytest.param("[]", id="top-level-list"),
        pytest.param('{"errors_per_pair": "not-a-list"}', id="errors_per_pair-string"),
        pytest.param('{"errors_per_pair": {"oops": []}}', id="errors_per_pair-object"),
        pytest.param('{"errors_per_pair": [{"pair_id": 2, "errors": []}]}', id="unknown-pair_id"),
        pytest.param('{"errors_per_pair": [{"pair_id": 1, "errors": "not-a-list"}]}', id="errors-not-a-list"),
        pytest.param('{"errors_per_pair": [{"pair_id": 1}]}', id="errors-missing"),
    ],
)
def test_stage_3b_malformed_shape_surfaces(malformed_payload, fake_client, ok, make_finding):
    """Valid JSON of the wrong shape is unusable; after retries it must raise rather than
    silently score the report as having no attribute errors."""
    gt = [make_finding("gt_1", clinical_significance="critical", text="nodule")]
    pred = [make_finding("p_1", clinical_significance="critical", text="lung nodule")]
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),
        *[malformed_payload] * (text_errors.DEFAULT_MAX_RETRIES + 1),
    )
    with pytest.raises(ValueError):
        _run_pair(gt, pred, "s", client)


def test_stage_3b_valid_shape_with_unusable_entries_normalises_to_empty(fake_client, ok, make_finding):
    """A correctly-shaped payload whose entries are not error objects is not a parse failure:
    the entries are dropped by normalisation and the pair scores via Stage 3a."""
    gt = [make_finding("gt_1", clinical_significance="critical", text="nodule")]
    pred = [make_finding("p_1", clinical_significance="critical", text="nodule")]
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),
        '{"errors_per_pair": [{"pair_id": 1, "errors": ["not-an-object", 3]}]}',
    )
    out = _run_pair(gt, pred, "s", client)
    assert out["muc_records"][0]["muc_category"] == "COR"
    assert out["muc_records"][0]["text_errors"] == []


def test_fallback_matching_is_listed_as_degraded(tmp_path, fake_client, ok, make_finding):
    _write(tmp_path / "gt" / "s1.json", [make_finding("gt_1")])
    _write(tmp_path / "pred" / "s1.json", [make_finding("p_1")])
    bad = ok({"matches": [_match("p_1", "gt_1"), _match("p_1", "bogus")], "unmatched_pred": [], "unmatched_gt": []})
    errors = ok({"errors_per_pair": [{"pair_id": 1, "errors": []}]})
    summary = _run_dataset(tmp_path / "gt", tmp_path / "pred", tmp_path / "out", fake_client(bad, bad, bad, errors))
    assert summary["metadata"]["degraded_reports"] == ["s1"]
    assert summary["metadata"]["n_reports"] == 1


def test_match_dataset_skips_series_with_cached_output(tmp_path, fake_client, make_finding):
    """A pre-existing matching/<series>.json is reused; no LLM call is issued for it."""
    gt_dir = tmp_path / "findings_gt"
    pred_dir = tmp_path / "findings_pred"
    out_dir = tmp_path / "out"
    _write(gt_dir / "s1.json", [make_finding("gt_1")])
    _write(pred_dir / "s1.json", [make_finding("p_1")])
    cached = {
        "matches": [_match("p_1", "gt_1")],
        "unmatched_pred": [],
        "unmatched_gt": [],
        "validation_fallback": False,
        "retries": 0,
        "matching_config": matching_inference._matching_config("fake", None, "none"),
        "findings_fingerprint": matching_inference._findings_fingerprint(
            [validate_and_normalize_finding(make_finding("gt_1"))],
            [validate_and_normalize_finding(make_finding("p_1"))],
            "",
        ),
    }
    _write(out_dir / "matching" / "s1.json", cached)

    client = fake_client()  # empty script — would fail if called
    _match_dataset(gt_dir, pred_dir, out_dir, client)
    assert client.calls == []  # no LLM call issued; cache was reused


@pytest.mark.parametrize("stale", ["config", "findings"])
def test_match_dataset_invalidates_stale_cache(stale, tmp_path, fake_client, ok, make_finding):
    """A cached matching/<series>.json built under another config, or from other findings
    under the same IDs, is re-matched rather than silently reused."""
    gt_dir = tmp_path / "findings_gt"
    pred_dir = tmp_path / "findings_pred"
    out_dir = tmp_path / "out"
    _write(gt_dir / "s1.json", [make_finding("gt_1", text="left nodule")])
    _write(pred_dir / "s1.json", [make_finding("p_1")])
    stale_record = {
        "matches": [_match("p_1", "gt_1")],
        "unmatched_pred": [],
        "unmatched_gt": [],
        "validation_fallback": False,
        "retries": 0,
        "matching_config": {"judge": "old-model", "fewshot": "old-bundle", "reasoning": "none"},
    }
    if stale == "findings":
        other = [validate_and_normalize_finding(make_finding("gt_1", text="right nodule"))]
        stale_record["matching_config"] = matching_inference._matching_config("fake", None, "none")
        stale_record["findings_fingerprint"] = matching_inference._findings_fingerprint(
            other, [validate_and_normalize_finding(make_finding("p_1"))], ""
        )
    _write(out_dir / "matching" / "s1.json", stale_record)

    client = fake_client(ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}))
    _match_dataset(gt_dir, pred_dir, out_dir, client)
    assert len(client.calls) == 1
    written = json.loads((out_dir / "matching" / "s1.json").read_text())
    assert written["matching_config"]["judge"] == "fake"


def test_match_dataset_failure_keeps_the_stored_matching(tmp_path, fake_client, ok, make_finding):
    """...without scoring it: it was made from other findings."""
    gt_dir, pred_dir, out_dir = tmp_path / "gt", tmp_path / "pred", tmp_path / "out"
    _write(gt_dir / "s1.json", [make_finding("g1")])
    _write(pred_dir / "s1.json", [make_finding("p1")])
    matched = ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []})
    errors = ok({"errors_per_pair": [{"pair_id": 1, "errors": []}]})
    _run_dataset(gt_dir, pred_dir, out_dir, fake_client(matched, errors))
    assert (out_dir / "matching" / "s1.json").exists()

    _write(pred_dir / "s1.json", [make_finding("p1", text="another finding")])
    with pytest.raises(RuntimeError, match="could be scored"):
        _run_dataset(gt_dir, pred_dir, out_dir, fake_client(ValueError("judge down")))
    assert (out_dir / "matching" / "s1.json").exists()


def test_retry_degraded_keeps_the_fallback_it_cannot_improve(tmp_path, fake_client, ok, make_finding):
    findings = {"s1": [validate_and_normalize_finding(make_finding("g1"))]}
    bad = ok({"matches": [_match("p_1", "gt_1"), _match("p_1", "bogus")], "unmatched_pred": [], "unmatched_gt": []})

    def _run(client, **kwargs):
        factory = lambda **_kw: client  # noqa: E731
        return match_dataset(findings, findings, "fake", results_dir=tmp_path, client_factory=factory, **kwargs)

    fallback = _run(fake_client(bad, bad, bad))["s1"]
    assert fallback["validation_fallback"]
    client = fake_client(ValueError("judge down"))
    assert _run(client, retry_degraded=True)["s1"]["matches"] == fallback["matches"]
    assert len(client.calls) == 1
    assert not (tmp_path / constants.FAILED_REPORTS_MATCHING_FILE).exists()


def test_stamp_findings_dir_discards_findings_from_another_config(tmp_path):
    findings_dir = tmp_path / "findings_pred"
    _write(findings_dir / "s1.json", [])
    _write(tmp_path / "findings_pred_config.json", {"extractor": "old"})
    _stamp_findings_dir(findings_dir, {"extractor": "new"})
    assert not any(findings_dir.glob("*.json"))
    assert json.loads((tmp_path / "findings_pred_config.json").read_text()) == {"extractor": "new"}


def test_score_pair_reuses_cached_text_errors(tmp_path, fake_client, make_finding):
    """A pre-existing attribute_errors/<series>.json is reused for Stage 3b; no LLM call issued."""
    gt = [make_finding("gt_1", text="left nodule")]
    pred = [make_finding("p_1", text="right nodule")]
    out_dir = tmp_path
    matches = [_match("p_1", "gt_1")]
    # Judge/reasoning come from the fake client; fewshot is the `score_pair` default.
    fingerprint = _fingerprint_matched_findings(
        matches,
        {f["finding_id"]: f for f in pred},
        {f["finding_id"]: f for f in gt},
        stage3b_config=_stage3b_config("fake", "none", None),
    )
    cached = {
        "matches": matches,
        "findings_fingerprint": fingerprint,
        "structured_errors_per_pair": [[]],
        "text_errors_per_pair": [[{"dimension": "location", "severity": "major", "reasoning": "cached"}]],
        "muc_records": [],
    }
    _write(out_dir / "attribute_errors" / "s.json", cached)

    matching_output = {"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}
    client = fake_client()  # empty — must not be called
    result = score_pair(
        matching_output=matching_output,
        findings_gt=gt,
        findings_pred=pred,
        series_uuid="s",
        client=client,
        output_dir=out_dir,
    )
    assert client.calls == []
    assert result["muc_records"][0]["text_errors"][0]["reasoning"] == "cached"


def test_score_pair_writes_per_report_metrics(tmp_path, fake_client, ok, make_finding):
    """A per_report_metrics/<series>.json with effective muc_counts + per-tier errors
    is written alongside attribute_errors."""
    gt = [make_finding("gt_1", clinical_significance="critical", text="right upper lobe nodule")]
    pred = [make_finding("p_1", clinical_significance="critical", text="right lower lobe nodule")]
    client = fake_client(
        ok({"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}),
        ok(
            {
                "errors_per_pair": [
                    {
                        "pair_id": 1,
                        "errors": [{"dimension": "location", "severity": "major", "reasoning": "upper vs lower lobe"}],
                    }
                ]
            }
        ),
    )
    _run_pair(gt, pred, "s1", client, output_dir=tmp_path)
    per_report = json.loads((tmp_path / "per_report_metrics" / "s1.json").read_text())
    assert per_report["metadata"]["series_uuid"] == "s1"
    # Per-pair totals: 1 matched pair (gt + pred) → both sides report 1.
    assert per_report["metadata"]["total_gt_findings"] == 1
    assert per_report["metadata"]["total_pred_findings"] == 1
    # PAR-with-major reclassifies to INC; output has 5 keys including PAR (=0 here).
    assert per_report["muc_counts"] == {"COR": 0, "PAR": 0, "INC": 1, "MIS": 0, "SPU": 0}
    triage = per_report["tiers"]["triage"]
    assert per_report["tiers"]["significant"]["errors_total"] == 1
    assert (triage["gt_total"], triage["fn_inc_total"]) == (1, 1)
    assert triage["recall"] == 0.0  # major attr error → miss
    # New per-pair fields: attribute_breakdown is included (dataset-symmetric).
    assert "attribute_breakdown" in per_report


def test_score_pair_invalidates_cache_when_matches_differ(tmp_path, fake_client, ok, make_finding):
    """If cached matches don't align with the current ones, Stage 3b is re-run from scratch."""
    gt = [make_finding("gt_1")]
    pred = [make_finding("p_1")]
    out_dir = tmp_path
    stale = {
        "matches": [_match("p_OLD", "g_OLD")],  # different pair → cache invalid
        "structured_errors_per_pair": [[]],
        "text_errors_per_pair": [[{"dimension": "location", "severity": "minor", "reasoning": "stale"}]],
        "muc_records": [],
    }
    _write(out_dir / "attribute_errors" / "s.json", stale)

    matching_output = {"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}
    client = fake_client(ok({"errors_per_pair": [{"pair_id": 1, "errors": []}]}))
    result = score_pair(
        matching_output=matching_output,
        findings_gt=gt,
        findings_pred=pred,
        series_uuid="s",
        client=client,
        output_dir=out_dir,
    )
    assert len(client.calls) == 1  # cache invalidated → LLM called
    assert result["muc_records"][0]["text_errors"] == []


def test_score_pair_invalidates_cache_when_finding_text_differs(tmp_path, fake_client, ok, make_finding):
    """Same matches + same finding_ids, but the on-disk finding text differs from the
    findings passed to `score_pair`: cache must invalidate so Stage 3b runs against
    the live finding text rather than reusing labels keyed off stale wording.
    """
    gt = [make_finding("gt_1", text="left lower lobe nodule")]
    pred = [make_finding("p_1", text="right lower lobe nodule")]
    out_dir = tmp_path
    stale_pred = [make_finding("p_1", text="OLD pred text — different from current")]
    stale_gt = [make_finding("gt_1", text="OLD gt text — different from current")]
    stale_fingerprint = _fingerprint_matched_findings(
        [_match("p_1", "gt_1")],
        {f["finding_id"]: f for f in stale_pred},
        {f["finding_id"]: f for f in stale_gt},
        stage3b_config=_stage3b_config("fake", "none", None),
    )
    stale = {
        "matches": [_match("p_1", "gt_1")],
        "findings_fingerprint": stale_fingerprint,
        "structured_errors_per_pair": [[]],
        "text_errors_per_pair": [[{"dimension": "location", "severity": "minor", "reasoning": "stale"}]],
        "muc_records": [],
    }
    _write(out_dir / "attribute_errors" / "s.json", stale)

    matching_output = {"matches": [_match("p_1", "gt_1")], "unmatched_pred": [], "unmatched_gt": []}
    client = fake_client(ok({"errors_per_pair": [{"pair_id": 1, "errors": []}]}))
    result = score_pair(
        matching_output=matching_output,
        findings_gt=gt,
        findings_pred=pred,
        series_uuid="s",
        client=client,
        output_dir=out_dir,
    )
    assert len(client.calls) == 1  # fingerprint mismatch → LLM called
    assert result["muc_records"][0]["text_errors"] == []


@pytest.mark.parametrize(
    "preds, gts, side_errors",
    [
        pytest.param(
            [("p_1", "bilateral", "abnormal")],
            [("gt_1", "left", "abnormal"), ("gt_2", "right", "abnormal")],
            0,
            id="bilateral-covers-left-and-right",
        ),
        pytest.param([("p_1", "left", "abnormal")], [("gt_1", "right", "abnormal")], 1, id="flip"),
        pytest.param(
            [("p_1", "left", "abnormal"), ("p_2", "right", "normal")],
            [("gt_1", "bilateral", "abnormal")],
            1,
            id="normal-finding-gives-no-side",
        ),
    ],
)
def test_score_pair_compares_sides_across_the_match_group(preds, gts, side_errors, fake_client, ok, make_finding):
    pred = [make_finding(i, laterality=side, clinical_status=status) for i, side, status in preds]
    gt = [make_finding(i, laterality=side, clinical_status=status) for i, side, status in gts]
    matches = [_match(p, g) for p, _, _ in preds for g, _, _ in gts]
    by_id = {f["finding_id"]: f for f in pred + gt}
    judged = sum(text_errors.needs_judge(by_id[m["pred_id"]], by_id[m["gt_id"]]) for m in matches)
    client = fake_client(
        ok({"matches": matches, "unmatched_pred": [], "unmatched_gt": []}),
        ok({"errors_per_pair": [{"pair_id": i, "errors": []} for i in range(1, judged + 1)]}),
    )
    out = _run_pair(gt, pred, "s_side", client)
    found = sum(e["dimension"] == "laterality" for r in out["muc_records"] for e in r["structured_errors"])
    assert found == side_errors
