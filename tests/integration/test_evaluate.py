"""`evaluate` and the stage commands, with a fake judge."""

from __future__ import annotations

import json

import pytest

import radmatch
from radmatch import cli, constants, io
from radmatch.llm_utils import llm_clients


class EchoClient(llm_clients.Client):
    """Answers Stage 1 only, with one abnormal finding per report line: the predictions are empty
    or fail, so nothing reaches the judge. A report holding "FAIL" raises."""

    def __init__(self):
        super().__init__(model="echo", max_tokens=1024)
        self.calls = 0
        self.prompts = []

    def complete(self, messages, response_format=None, max_tokens=None, timeout=None) -> str:
        self.calls += 1
        user = messages[-1]["content"]
        self.prompts.append(user)
        assert response_format["json_schema"]["name"] == "findings_output", "nothing to match"
        if "FAIL" in user:
            raise ValueError("judge down")
        lines = [line for line in user.splitlines() if line.startswith("- ")]
        finding = {"clinical_status": "abnormal", "clinical_significance": "notable"}
        finding |= {"laterality": None, "comparison": None, "measurements": []}
        return json.dumps({"findings": [{"text": line[2:], **finding} for line in lines]})


def _evaluate(references, predictions, client=None, **kwargs):
    client = client or EchoClient()
    return radmatch.evaluate(
        references, predictions, fewshot=None, workers=1, client_factory=lambda **_kw: client, **kwargs
    )


def _errors(report):
    return report["tiers"]["significant"]["errors_total"]


def test_empty_prediction_misses_every_reference_finding():
    results = _evaluate(["- effusion\n- nodule", "- mass"], ["", "  \n"])
    assert [_errors(r) for r in results["per_report"]] == [2, 1]
    assert results["tiers"]["significant"]["fn_per_report"] == 1.5
    assert results["metadata"]["n_failed_reports"] == 0


def test_matched_findings_go_through_every_stage(tmp_path, fake_client, ok, make_finding):
    client = fake_client(
        ok({"findings": [make_finding("g", text="large effusion"), make_finding("g", text="nodule")]}),
        ok({"findings": [make_finding("p", text="small effusion")]}),
        ok(
            {
                "matches": [{"pred_id": "p_1", "gt_id": "gt_1", "reasoning": "same"}],
                "unmatched_pred": [],
                "unmatched_gt": ["gt_2"],
            }
        ),
        ok({"errors_per_pair": [{"pair_id": 1, "errors": []}]}),
    )
    first = _evaluate(["- x"], ["- y"], client, output_dir=tmp_path)
    assert first["muc_counts"]["COR"] == 1
    assert [_errors(r) for r in first["per_report"]] == [1]
    assert len(client.calls) == 4
    assert _evaluate(["- x"], ["- y"], client, output_dir=tmp_path)["per_report"] == first["per_report"]


def test_failed_reports_are_none_and_excluded():
    """12 reports, so that the order of the inputs is not the order of the names."""
    predictions = [""] * 12
    predictions[2] = "FAIL"
    references = ["- x\n" * (i % 3 + 1) for i in range(11)] + [""]
    results = _evaluate(references, predictions)
    expected = [i % 3 + 1 for i in range(11)] + [None]
    expected[2] = None
    assert [r and _errors(r) for r in results["per_report"]] == expected
    assert results["metadata"]["failed_reports"] == ["11", "2"]
    assert results["metadata"]["n_reports"] == 10
    scored = [e for e in expected if e is not None]
    assert results["tiers"]["significant"]["errors_per_report"] == sum(scored) / len(scored)


def test_failures_do_not_leave_the_scores_of_an_earlier_run(tmp_path):
    results_dir = tmp_path / constants.RESULTS_DIR
    _evaluate(["- x", "- y"], ["", ""], output_dir=tmp_path)
    _evaluate(["- x", "- y"], ["", "FAIL"], output_dir=tmp_path)
    assert [p.name for p in (results_dir / constants.PER_REPORT_METRICS_DIR).iterdir()] == ["0.json"]

    summary = io.load_json(results_dir / constants.SUMMARY_FILE)
    with pytest.raises(RuntimeError, match="could be scored"):
        _evaluate(["- x", "- y"], ["FAIL", "FAIL"], output_dir=tmp_path)
    assert io.load_json(results_dir / constants.SUMMARY_FILE) == summary


def test_output_dir_resumes_and_follows_the_inputs(tmp_path):
    client = EchoClient()
    _evaluate(["- x", "- y"], ["", ""], client, output_dir=tmp_path)
    assert client.calls == 2
    results = _evaluate(["- x", "- y\n- z"], ["", ""], client, output_dir=tmp_path)
    assert client.calls == 3
    assert [_errors(r) for r in results["per_report"]] == [1, 2]
    _evaluate(["- x", "- y\n- z"] + ["- x"] * 9, [""] * 11, client, output_dir=tmp_path)
    assert client.calls == 12
    (tmp_path / constants.RESULTS_DIR / constants.FINDINGS_GT_DIR / "0.json").write_text("")
    _evaluate(["- x"], [""], client, output_dir=tmp_path)
    assert client.calls == 13


def test_nothing_is_written_without_output_dir(tmp_path, monkeypatch):
    """...and the scores are those of a run that writes its outputs."""
    monkeypatch.chdir(tmp_path)
    inputs = (["- x\n- y", "- z", "- x"], ["", "", "FAIL"])
    in_memory = _evaluate(*inputs)
    assert not any(tmp_path.iterdir())
    on_disk = _evaluate(*inputs, output_dir=tmp_path / "out")
    for results in (in_memory, on_disk):
        for field in ("timestamp", "runtime"):
            results["metadata"].pop(field)
    assert in_memory == on_disk

    results_dir = tmp_path / "out" / constants.RESULTS_DIR
    summary = io.load_json(results_dir / constants.SUMMARY_FILE)
    assert summary["tiers"] == on_disk["tiers"]
    assert io.load_json(results_dir / constants.PER_REPORT_METRICS_DIR / "0.json") == on_disk["per_report"][0]


def test_retry_pass_redoes_only_the_missing_reports():
    class FlakyClient(EchoClient):
        def complete(self, messages, **kwargs):
            if self.calls == 0:
                self.calls += 1
                raise ValueError("judge down")
            return super().complete(messages, **kwargs)

    client = FlakyClient()
    results = _evaluate(["- x", "- y"], ["", ""], client)
    assert results["metadata"]["n_failed_reports"] == 0
    assert client.calls == 3


@pytest.mark.parametrize("extract_indications", [False, True])
def test_reference_without_prediction_is_listed_as_failed(tmp_path, monkeypatch, caplog, extract_indications):
    client = IndicationClient()
    options = {"output_dir": tmp_path, "extract_indications": extract_indications}
    results = _evaluate({"b": "- x", "a": "- y", "c": "- z"}, {"a": "", "c": None}, client, **options)
    assert "1 reference(s) have no prediction" in caplog.text
    assert "Retry pass" not in caplog.text
    assert [r and _errors(r) for r in results["per_report"].values()] == [1, None, None]
    assert list(results["per_report"]) == ["a", "c", "b"]
    assert results["metadata"]["failed_reports"] == ["b", "c"]
    assert results["tiers"]["significant"]["errors_per_report"] == 1
    assert len(client.prompts) == (2 if extract_indications else 1)  # nothing is asked about "b" and "c"

    results_dir = tmp_path / constants.RESULTS_DIR
    failures = io.load_json(results_dir / constants.FAILED_REPORTS_FILE)
    assert {f["series_uuid"] for f in failures} == {"b", "c"}
    monkeypatch.setenv("RADMATCH_LOCAL_BASE_URL", "http://localhost/v1")
    indications = ["--indications", str(results_dir / constants.INDICATIONS_DIR)] if extract_indications else []
    cli.main(["score", "--output-dir", str(tmp_path), *indications])
    assert io.load_json(results_dir / constants.SUMMARY_FILE)["metadata"]["failed_reports"] == ["b", "c"]


def test_extract_findings_command_lists_the_missing_predictions(tmp_path, monkeypatch):
    for side, names in (("gt", "ab"), ("pred", "a")):
        (tmp_path / side).mkdir()
        for name in names:
            (tmp_path / side / f"{name}.txt").write_text("- x")
    seen = {}
    monkeypatch.setattr("radmatch.extract_findings", lambda **kwargs: seen.update(kwargs) or ({}, {"a": []}))
    dirs = ["--reports-gt", str(tmp_path / "gt"), "--reports-pred", str(tmp_path / "pred")]
    cli.main(["extract_findings", *dirs, "--output-dir", str(tmp_path / "out")])
    assert seen["predictions"] == {"a": "- x", "b": None}


def test_stored_findings_without_prediction_are_listed_as_failed(tmp_path, monkeypatch):
    finding = {"finding_id": "g1", "text": "x", "clinical_status": "abnormal", "clinical_significance": "notable"}
    results = _evaluate(None, {"a": ""}, findings_gt={"a": [finding], "b": [finding]}, output_dir=tmp_path)
    assert results["metadata"]["failed_reports"] == ["b"]
    monkeypatch.setenv("RADMATCH_LOCAL_BASE_URL", "http://localhost/v1")
    cli.main(["score", "--output-dir", str(tmp_path)])
    summary = io.load_json(tmp_path / constants.RESULTS_DIR / constants.SUMMARY_FILE)
    assert summary["metadata"]["failed_reports"] == ["b"]


def test_an_unreadable_stored_findings_file_fails_its_report_alone(tmp_path, monkeypatch):
    monkeypatch.setattr("radmatch.pipeline.build_client", lambda **_kw: EchoClient())
    monkeypatch.setenv("RADMATCH_LOCAL_BASE_URL", "http://localhost/v1")
    finding = {"finding_id": "g1", "text": "x", "clinical_status": "abnormal", "clinical_significance": "notable"}
    io.save_json([finding], tmp_path / "gt" / "a.json")
    (tmp_path / "gt" / "b.json").write_text("[{")
    io.save_texts({"a": "", "b": ""}, tmp_path / "pred")
    dirs = ["--findings-gt", str(tmp_path / "gt"), "--reports-pred", str(tmp_path / "pred")]
    cli.main(["evaluate", *dirs, "--output-dir", str(tmp_path)])
    summary = io.load_json(tmp_path / constants.RESULTS_DIR / constants.SUMMARY_FILE)
    assert (summary["metadata"]["n_reports"], summary["metadata"]["failed_reports"]) == (1, ["b"])


def test_missing_prediction_is_not_scored_on_findings_of_0_3_9(tmp_path):
    finding = {"finding_id": "g1", "text": "x", "clinical_status": "abnormal", "clinical_significance": "notable"}
    stored = tmp_path / constants.RESULTS_DIR / constants.FINDINGS_PRED_DIR / "b.json"
    io.save_json([], stored)  # without a recorded input
    results = _evaluate(None, {"a": ""}, findings_gt={"a": [finding], "b": [finding]}, output_dir=tmp_path)
    assert results["metadata"]["failed_reports"] == ["b"]
    assert not stored.exists()


def test_dictionaries_are_paired_by_id():
    results = _evaluate({"b": "- x\n- y", "a": "- z"}, {"a": "", "b": "", "c": ""})
    assert list(results["per_report"]) == ["a", "b", "c"]
    assert [r and _errors(r) for r in results["per_report"].values()] == [1, 2, None]
    assert results["metadata"]["failed_reports"] == ["c"]
    with pytest.raises(ValueError, match="both lists or both dictionaries"):
        _evaluate({"a": "- z"}, [""])


def test_stored_findings_replace_the_references():
    client = EchoClient()
    findings = [{"finding_id": "g1", "text": "x", "clinical_status": "abnormal", "clinical_significance": "notable"}]
    results = _evaluate(None, [""], client, findings_gt=[findings])
    assert [_errors(r) for r in results["per_report"]] == [1]
    assert client.calls == 0
    with pytest.raises(ValueError, match="findings_gt"):
        _evaluate(None, [""])


def test_indications_are_given_or_extracted(monkeypatch):
    client = EchoClient()
    _evaluate(["- x"], [""], client, indications=["chronic cough"])
    assert "chronic cough" in client.prompts[0]

    seen = {}

    def _extract(reports, *_args, **_kwargs):
        seen.update(reports)
        return {"0": "fall from height"}

    monkeypatch.setattr("radmatch.indication_extraction.inference.extract_indications", _extract)
    client = EchoClient()
    _evaluate(["- x"], [""], client, extract_indications=True)
    assert seen == {"0": "- x"}
    assert "fall from height" in client.prompts[0]

    with pytest.raises(ValueError, match="mutually exclusive"):
        _evaluate(["- x"], [""], indications=["cough"], extract_indications=True)
    with pytest.raises(ValueError, match="No id of `indications`"):
        _evaluate({"a": "- x"}, {"a": ""}, indications={"b": "cough"})


@pytest.mark.parametrize(
    ("references", "predictions", "indications"), [([], [], None), (["a"], [], None), (["a"], ["b"], [])]
)
def test_rejects_unaligned_inputs(references, predictions, indications):
    with pytest.raises(ValueError, match="equal length|empty"):
        _evaluate(references, predictions, indications=indications)
    with pytest.raises(ValueError, match="single string"):
        _evaluate("a", "b")


@pytest.mark.parametrize(
    ("predictions", "message"),
    [
        ({1: "a"}, "the id 1"),
        ({"a/b": "a"}, "the id 'a/b'"),
        ({"": "a"}, "the id ''"),
        ({"a": float("nan")}, "None for"),
    ],
)
def test_rejects_unusable_ids_and_texts(predictions, message):
    with pytest.raises(ValueError, match=message):
        _evaluate(predictions, predictions)


def test_unknown_bundle_fails_before_any_llm_call():
    client = EchoClient()
    with pytest.raises(ValueError, match="Shipped bundles"):
        radmatch.evaluate(["- x"], ["- x"], fewshot="chest-xray", client_factory=lambda **_kw: client)
    assert client.calls == 0


def test_base_url_goes_to_the_local_models_only(monkeypatch):
    monkeypatch.delenv("RADMATCH_LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    options = {"fewshot": None, "base_url": "http://arg/v1", "llm_judge": "gpt-5.2"}
    with pytest.raises(ValueError, match="base_url"):
        radmatch.evaluate(["- x"], [""], **options)
    with pytest.raises(EnvironmentError, match="OPENAI_API_KEY"):
        radmatch.evaluate(["- x"], [""], llm_extractor="local:m", **options)


class IndicationClient(EchoClient):
    def complete(self, messages, response_format=None, **kwargs) -> str:
        if response_format["json_schema"]["name"] != "indication_output":
            return super().complete(messages, response_format=response_format, **kwargs)
        self.prompts.append(messages[-1]["content"])
        return json.dumps({"indication": "from " + messages[-1]["content"].split("- ")[-1]})


def test_extracted_indications_follow_the_reports(tmp_path):
    def _run(reference, **kwargs):
        client = IndicationClient()
        _evaluate([reference], [""], client, output_dir=tmp_path, **kwargs)
        return client.prompts

    first = _run("- x", extract_indications=True)
    assert len(first) == 2 and "from x" in first[1]
    assert _run("- x", extract_indications=True) == []
    changed = _run("- y", extract_indications=True)
    assert len(changed) == 2 and "from y" in changed[1]
    assert "given" in _run("- y", indications=["given"])[0]
    assert "from y" in _run("- y", extract_indications=True)[1]


@pytest.mark.parametrize("n_failures", [1, 3])
def test_failed_indication_extraction_is_retried_then_listed(tmp_path, n_failures):
    class FlakyIndicationClient(IndicationClient):
        failures = 0

        def complete(self, messages, response_format=None, **kwargs) -> str:
            is_indication = response_format["json_schema"]["name"] == "indication_output"
            if is_indication and messages[-1]["content"] == "- y" and self.failures < n_failures:
                self.failures += 1
                raise ValueError("judge down")
            return super().complete(messages, response_format=response_format, **kwargs)

    client = FlakyIndicationClient()
    results = _evaluate(["- x", "- y"], ["", ""], client, output_dir=tmp_path, extract_indications=True)
    recovered = n_failures == 1
    assert results["metadata"]["failed_reports"] == ([] if recovered else ["1"])
    failed_path = tmp_path / constants.RESULTS_DIR / constants.INDICATIONS_DIR / constants.FAILED_REPORTS_FILE
    assert failed_path.exists() != recovered
    assert client.calls == (2 if recovered else 1)  # Stage 1 never runs without the indication


def test_malformed_indication_reply_is_a_failure(fake_client):
    client = fake_client("{}", '{"indication": ""}')
    options = {"workers": 1, "client_factory": lambda **_kw: client}
    assert radmatch.extract_indications({"a": "- x", "b": "- y"}, "fake", **options) == {"b": ""}


def test_given_indications_are_not_taken_for_extracted_ones(tmp_path):
    client = IndicationClient()
    _evaluate(["- x"], [""], client, output_dir=tmp_path, extract_indications=True)
    radmatch.extract_findings(
        {"0": "- x"},
        {"0": ""},
        "fake",
        indications={"0": "given"},
        results_dir=tmp_path / constants.RESULTS_DIR,
        client_factory=lambda **_kw: client,
    )
    assert "given" in client.prompts[-1]
    _evaluate(["- x"], [""], client, output_dir=tmp_path, extract_indications=True)
    assert "from x" in client.prompts[-1]


def test_score_command_rejects_a_matching_made_with_another_indication(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("RADMATCH_LOCAL_BASE_URL", "http://localhost:1/v1")
    client = EchoClient()
    client.model = llm_clients._served_model_name(constants.DEFAULT_MODEL)
    _evaluate(["- x"], [""], client, output_dir=tmp_path, indications=["cough"])
    with pytest.raises(SystemExit, match="could be scored"):
        cli.main(["score", "--output-dir", str(tmp_path)])
    assert "run `radmatch match` again" in caplog.text
    # Everything is cached: the server is not called.
    indications = tmp_path / constants.RESULTS_DIR / constants.INDICATIONS_DIR
    cli.main(["score", "--output-dir", str(tmp_path), "--indications", str(indications)])


def test_score_command_leaves_out_the_matchings_of_another_config(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("RADMATCH_LOCAL_BASE_URL", "http://localhost/v1")
    _evaluate(["- x", "- y"], ["", ""], output_dir=tmp_path)
    results_dir = tmp_path / constants.RESULTS_DIR
    path = results_dir / constants.MATCHING_DIR / "1.json"
    io.save_json({**io.load_json(path), "matching_config": {"judge": "old"}}, path)
    cli.main(["score", "--output-dir", str(tmp_path)])
    assert "1 matching(s) not made with the config" in caplog.text
    assert io.load_json(results_dir / constants.SUMMARY_FILE)["metadata"]["failed_reports"] == ["1"]


@pytest.mark.parametrize("function", ["extract_findings", "match_dataset", "extract_indications"])
def test_stage_command_fails_when_every_report_does(tmp_path, monkeypatch, function):
    _evaluate(["- x"], [""], output_dir=tmp_path)
    reports = str(tmp_path / constants.RESULTS_DIR / constants.REPORTS_GT_DIR)
    monkeypatch.setattr(f"radmatch.{function}", lambda *_a, **_kw: ({}, {}) if function == "extract_findings" else {})
    argv = {
        "extract_findings": ["extract_findings", "--reports-gt", reports, "--reports-pred", reports],
        "match_dataset": ["match"],
        "extract_indications": ["extract_indications", "--reports", reports],
    }[function]
    with pytest.raises(SystemExit, match="could be"):
        cli.main([*argv, "--output-dir", str(tmp_path)])


def test_score_command_counts_the_reports_lost_before_it(tmp_path, monkeypatch):
    monkeypatch.setenv("RADMATCH_LOCAL_BASE_URL", "http://localhost/v1")
    _evaluate(["- x", "- y"], ["", "FAIL"], output_dir=tmp_path)
    cli.main(["score", "--output-dir", str(tmp_path)])
    summary = io.load_json(tmp_path / constants.RESULTS_DIR / constants.SUMMARY_FILE)
    assert summary["metadata"]["failed_reports"] == ["1"]


@pytest.mark.parametrize("command", ["match", "score"])
def test_mistyped_output_dir_is_an_error(tmp_path, command):
    with pytest.raises(SystemExit, match="No Stage 1 findings"):
        cli.main([command, "--output-dir", str(tmp_path / "typo")])
    assert not any(tmp_path.iterdir())


def test_limit_keeps_the_first_predictions_and_their_references(tmp_path, monkeypatch, caplog):
    client = EchoClient()
    monkeypatch.setenv("RADMATCH_LOCAL_BASE_URL", "http://localhost/v1")
    monkeypatch.setattr("radmatch.pipeline.build_client", lambda **_kw: client)
    for side in ("gt", "pred"):
        (tmp_path / side).mkdir()
        for name in ("a", "b", "c"):
            (tmp_path / side / f"{name}.txt").write_text("- x" if side == "gt" else "")
    argv = ["evaluate", "--reports-gt", str(tmp_path / "gt"), "--reports-pred", str(tmp_path / "pred")]
    cli.main([*argv, "--output-dir", str(tmp_path / "out"), "--limit", "2"])
    assert client.calls == 2
    assert "have no prediction" not in caplog.text
    with pytest.raises(SystemExit):
        cli.main([*argv, "--output-dir", str(tmp_path / "out"), "--limit", "0"])
