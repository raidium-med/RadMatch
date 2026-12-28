"""Stage 1 — extract findings from radiology reports using an LLM."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Mapping, Sequence

from radmatch import constants, io
from radmatch.finding_extraction import extract_utils
from radmatch.llm_utils import llm_clients, prompts

logger = logging.getLogger(__name__)

# Extra attempts on a malformed reply, each told what was wrong.
_MAX_RETRIES: int = 2

# Deliberately soft on enum values (open `string` for clinical_*, laterality, comparison,
# measurement.category) — `extract_utils.validate_and_normalize_finding` normalizes
# them downstream, as Stage 3b does after its own soft schema.
_FINDINGS_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "findings_output",
        "schema": {
            "type": "object",
            "properties": {
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "string"},
                            "clinical_status": {"type": "string"},
                            "clinical_significance": {"type": "string"},
                            "laterality": {"type": ["string", "null"]},
                            "comparison": {"type": ["string", "null"]},
                            "measurements": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "value": {"type": "number"},
                                        "unit": {"type": ["string", "null"]},
                                        "category": {"type": "string"},
                                    },
                                    "required": ["value", "unit", "category"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": [
                            "text",
                            "clinical_status",
                            "clinical_significance",
                            "laterality",
                            "comparison",
                            "measurements",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["findings"],
            "additionalProperties": False,
        },
    },
}


# ============================================================================
# Per-report extraction
# ============================================================================


def _extract_one_report(
    series_uuid: str,
    report_text: str | None,
    client: llm_clients.Client,
    fewshot_messages: tuple[dict, ...],
    indication: str = "",
    allow_empty: bool = False,
) -> list[dict]:
    """The findings of a single report. With `allow_empty`, an empty report has none instead of
    being a failure."""
    if report_text is None:
        raise ValueError("Report is missing or unreadable")
    if not report_text:
        if allow_empty:
            return []
        raise ValueError("Report is empty")

    messages = prompts.build_messages(
        prompts.load_prompt(prompts.PROMPT_FINDING_EXTRACTION),
        report_text,
        fewshot_messages,
        indication=indication or None,
    )
    correction = {
        "role": "user",
        "content": 'Your previous reply was rejected. Return one valid JSON object with a "findings" array of objects.',
    }
    for attempt in range(_MAX_RETRIES + 1):
        content = llm_clients.call_llm(
            client, messages if attempt == 0 else [*messages, correction], response_format=_FINDINGS_SCHEMA
        )
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            reason = "JSON parsing failed for API response"
        else:
            findings = raw.get("findings") if isinstance(raw, dict) else None
            if isinstance(findings, list) and all(isinstance(f, dict) for f in findings):
                return extract_utils.extract_findings_list(findings, series_uuid)
            reason = 'LLM response missing a "findings" array of objects'
        logger.warning(
            "[Report %s] Stage 1 attempt %d/%d failed: %s", series_uuid, attempt + 1, _MAX_RETRIES + 1, reason
        )
    raise ValueError(reason)


# ============================================================================
# Dataset-level extraction
# ============================================================================


def _stamp_findings_dir(findings_dir: Path, config: dict[str, object]) -> None:
    """Keep `findings_dir` single-config: if another config stamped it, discard its findings
    so they are re-extracted. An unstamped directory is adopted as-is."""
    stamp_path = findings_dir.parent / f"{findings_dir.name}_config.json"
    if stamp_path.exists() and io.load_json(stamp_path, raise_on_error=False) != config:
        logger.info("%s was extracted with a different config; discarding it", findings_dir.name)
        for stale in findings_dir.glob("*.json"):
            stale.unlink()
    io.save_json(config, stamp_path)


def _extract_side(
    reports: Mapping[str, str | None],
    findings_dir: Path | None,
    config: dict[str, object],
    client_factory,
    fewshot_messages: tuple[dict, ...],
    workers: int,
    indications: Mapping[str, str | None],
    allow_empty: bool = False,
) -> tuple[dict[str, list[dict]], list[dict]]:
    """Findings and failures of one side (GT or pred). With `findings_dir`, reports that already
    have findings there from the same config, text and indication are read back, not re-extracted;
    those of a missing report are dropped."""
    findings: dict[str, list[dict]] = {}
    if findings_dir:
        findings_dir.mkdir(parents=True, exist_ok=True)
        _stamp_findings_dir(findings_dir, config)
        for series_uuid in (s for s, text in reports.items() if text is None):
            (findings_dir / f"{series_uuid}.json").unlink(missing_ok=True)
        inputs = {s: io.fingerprint([text, indications.get(s) or ""]) for s, text in reports.items()}
        io.discard_changed_inputs(inputs, findings_dir, ".json", adopt_unrecorded=True)
        findings = {s: f for s, f in extract_utils.load_findings(findings_dir).items() if s in reports}
    to_process = [s for s in reports if s not in findings]
    logger.info("%d report(s) to process, %d cached", len(to_process), len(findings))

    client = client_factory(model=config["extractor"], reasoning=config["reasoning"]) if to_process else None

    def _extract(series_uuid: str) -> list[dict]:
        extracted = _extract_one_report(
            series_uuid,
            reports[series_uuid],
            client,
            fewshot_messages,
            indications.get(series_uuid) or "",
            allow_empty=allow_empty,
        )
        if findings_dir:
            io.save_json(extracted, findings_dir / f"{series_uuid}.json")
        return extracted

    extracted, failures = io.run_per_report(to_process, _extract, workers, "Finding extraction")
    return findings | extracted, failures


def _adopt_findings(
    stored: Mapping[str, list[dict]], series_uuids: Sequence[str], findings_dir: Path | None, workers: int
) -> tuple[dict[str, list[dict]], list[dict]]:
    """`_extract_side` for reference findings that already exist."""

    def _adopt(series_uuid: str) -> list[dict]:
        given = stored.get(series_uuid)
        if given is None:
            raise ValueError("No stored findings")
        if not isinstance(given, list) or not all(isinstance(f, dict) and f.get("finding_id") for f in given):
            raise ValueError("Stored findings are not a list of findings with a finding_id")
        adopted = [extract_utils.project_to_canonical_finding(f) for f in given]
        if findings_dir:
            io.save_json(adopted, findings_dir / f"{series_uuid}.json")
        return adopted

    if findings_dir:
        # Not extracted from the texts, so a later run that extracts them must not adopt these.
        io.save_json({"findings_gt": "given"}, findings_dir.parent / f"{findings_dir.name}_config.json")
    return io.run_per_report(series_uuids, _adopt, workers, "Finding adoption")


# ============================================================================
# Top-level orchestrator
# ============================================================================


def _side_summary_lines(label: str, findings: Mapping[str, list[dict]], failures: Sequence[dict]) -> list[str]:
    """Format one side of the EXTRACTION SUMMARY block."""
    n_findings = sum(map(len, findings.values()))
    return [
        f"{label}:",
        f"  Reports with findings: {len(findings):6d}",
        f"  Reports failed:        {len(failures):6d}",
        f"  Total findings:        {n_findings:6d}",
        f"  Avg findings/report:   {n_findings / max(1, len(findings)):6.1f}",
        "",
    ]


def extract_findings(
    references: Mapping[str, str | None] | None,
    predictions: Mapping[str, str | None],
    llm_extractor: str,
    fewshot: str | None = None,
    workers: int = 15,
    reasoning: str = "none",
    findings_gt: Mapping[str, list[dict]] | None = None,
    indications: Mapping[str, str | None] | None = None,
    results_dir: Path | str | None = None,
    client_factory=llm_clients.build_client,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Extract the findings of `{series_uuid: text}` reports, returned as
    `(findings_gt, findings_pred)`, both `{series_uuid: findings}` without the failed reports.

    Reference findings come from `references`, or from `findings_gt` when they were already
    extracted. Only the series of `predictions` are processed. An empty predicted report has
    no findings; an empty reference is a failure. `indications` is injected as context.
    A prediction is extracted only once its reference findings are there. A `None` prediction is
    a failure, and its reference is not extracted.

    With `results_dir`, findings are written to `findings_{gt,pred}/` and reused by the next
    run, next to a copy of the reports and indications.
    `client_factory(model, reasoning) -> Client` overrides construction
    for testing.
    """
    if references is None and findings_gt is None:
        raise ValueError("Either `references` or `findings_gt` must be provided")
    indications = indications or {}
    results_dir = Path(results_dir) if results_dir else None

    io.log_stage_banner(
        "FINDING EXTRACTION (Stage 1)",
        [
            ("model", llm_extractor),
            ("reports", len(predictions)),
            ("references", "texts" if findings_gt is None else "stored findings"),
            ("output", results_dir),
            ("fewshot", fewshot),
            ("workers", workers),
            ("reasoning", reasoning),
            ("indications", sum(1 for s in predictions if indications.get(s))),
        ],
    )

    fewshot_messages = prompts.extraction_fewshot_messages(fewshot)
    config = {
        "extractor": llm_extractor,
        "fewshot": fewshot,
        "reasoning": reasoning,
        "prompt_hash": prompts.prompt_fingerprint(prompts.PROMPT_FINDING_EXTRACTION),
        "fewshot_hash": io.fingerprint(fewshot_messages),
        "schema_hash": io.fingerprint(_FINDINGS_SCHEMA),
    }

    if results_dir:
        for series_uuid in predictions:
            path = results_dir / constants.INDICATIONS_DIR / f"{series_uuid}.txt"
            text = indications.get(series_uuid)
            if text is not None and not (path.exists() and io.read_text_file(path) == text):
                # A later run must not take the given indications for extracted ones.
                (results_dir / f"{constants.INDICATIONS_DIR}_inputs.json").unlink(missing_ok=True)
                break
        for name, texts in (
            (constants.REPORTS_GT_DIR, references),
            (constants.REPORTS_PRED_DIR, predictions),
            (constants.INDICATIONS_DIR, indications),
        ):
            if texts:
                io.save_texts({s: texts[s] for s in predictions if s in texts}, results_dir / name)

    logger.info("(1) Ground truth")
    gt_dir = results_dir / constants.FINDINGS_GT_DIR if results_dir else None
    if findings_gt is not None:
        gt, gt_failures = _adopt_findings(findings_gt, list(predictions), gt_dir, workers)
    else:
        gt_reports = {s: references.get(s) for s, text in predictions.items() if text is not None}
        gt, gt_failures = _extract_side(
            gt_reports, gt_dir, config, client_factory, fewshot_messages, workers, indications
        )

    logger.info("(2) Predictions")
    pred_dir = results_dir / constants.FINDINGS_PRED_DIR if results_dir else None
    pred_reports = {s: text for s, text in predictions.items() if text is None or s in gt}
    pred, pred_failures = _extract_side(
        pred_reports, pred_dir, config, client_factory, fewshot_messages, workers, indications, allow_empty=True
    )

    if results_dir:
        failures = [{"side": "gt", **f} for f in gt_failures] + [{"side": "pred", **f} for f in pred_failures]
        io.save_failures(failures, results_dir / constants.FAILED_REPORTS_FILE)

    io.log_stage_summary(
        "EXTRACTION SUMMARY",
        _side_summary_lines("PREDICTED REPORTS", pred, pred_failures)
        + _side_summary_lines("GROUND TRUTH REPORTS", gt, gt_failures),
    )
    return gt, pred
