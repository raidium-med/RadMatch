"""Stage 2 entry points — per-pair matching and dataset-level orchestration."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Mapping

from radmatch import constants, io
from radmatch.llm_utils import llm_clients, prompts
from radmatch.matching.utils import MATCHING_SCHEMA, build_matching_messages, canonical_order, validate_matching_output

logger = logging.getLogger(__name__)


DEFAULT_MAX_RETRIES: int = 2
_MATCHING_TIMEOUT_S: float = 3 * constants.LLM_REQUEST_TIMEOUT_S


# ============================================================================
# Per-pair matching
# ============================================================================


def _fallback_match_result(
    parsed: object,
    input_pred_ids: set[str],
    input_gt_ids: set[str],
    pred_id_order: list[str],
    retries: int,
) -> dict | None:
    """Salvage individually valid matches from an invalid response; orphan IDs → unmatched.

    `parsed` is whatever the LLM returned — possibly malformed (non-dict top level,
    non-list `matches`, non-dict match entries). Skip anything that isn't a usable
    `{pred_id, gt_id, reasoning}` object rather than crashing on `.get()`. None when no
    match is left, unless the response says itself that nothing matches (`"matches": []`).
    """
    accepted: list[dict] = []
    seen_pred: set[str] = set()
    seen_gt: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    raw_matches = parsed.get("matches") if isinstance(parsed, dict) else None
    if not isinstance(raw_matches, list):
        return None
    # N:N matching — both pred and gt may repeat across rows. Only dedupe on the
    # exact (pred_id, gt_id) pair so a duplicated row from the LLM doesn't land twice.
    for m in raw_matches:
        if not isinstance(m, dict):
            continue
        pid = m.get("pred_id")
        gid = m.get("gt_id")
        if not isinstance(pid, str) or not isinstance(gid, str):
            continue
        if pid in input_pred_ids and gid in input_gt_ids and (pid, gid) not in seen_pairs:
            accepted.append({"pred_id": pid, "gt_id": gid, "reasoning": m.get("reasoning", "")})
            seen_pred.add(pid)
            seen_gt.add(gid)
            seen_pairs.add((pid, gid))
    if raw_matches and not accepted:
        return None
    return {
        "matches": canonical_order(accepted, pred_id_order),
        "unmatched_pred": sorted(input_pred_ids - seen_pred),
        "unmatched_gt": sorted(input_gt_ids - seen_gt),
        "validation_fallback": True,
        "retries": retries,
    }


def match_findings(
    pred_findings: list[dict],
    gt_findings: list[dict],
    series_uuid: str,
    client: llm_clients.Client,
    fewshot: str | None = None,
    indication: str = "",
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict:
    """`_match_aliased` on short ids (`p_1`, `gt_1`, as in the few-shot examples) mapped back to the finding ids:
    the ids are long and every output row repeats two of them."""
    pred_alias = {f["finding_id"]: f"p_{i}" for i, f in enumerate(pred_findings, start=1)}
    gt_alias = {f["finding_id"]: f"gt_{i}" for i, f in enumerate(gt_findings, start=1)}
    if len(pred_alias) < len(pred_findings) or len(gt_alias) < len(gt_findings):  # duplicate ids: no aliasing
        return _match_aliased(pred_findings, gt_findings, series_uuid, client, fewshot, indication, max_retries)
    result = _match_aliased(
        [{**f, "finding_id": pred_alias[f["finding_id"]]} for f in pred_findings],
        [{**f, "finding_id": gt_alias[f["finding_id"]]} for f in gt_findings],
        series_uuid,
        client,
        fewshot,
        indication,
        max_retries,
    )
    pred_id = {v: k for k, v in pred_alias.items()}
    gt_id = {v: k for k, v in gt_alias.items()}
    return {
        **result,
        "matches": [{**m, "pred_id": pred_id[m["pred_id"]], "gt_id": gt_id[m["gt_id"]]} for m in result["matches"]],
        "unmatched_pred": [pred_id[i] for i in result["unmatched_pred"]],
        "unmatched_gt": [gt_id[i] for i in result["unmatched_gt"]],
    }


def _match_aliased(
    pred_findings: list[dict],
    gt_findings: list[dict],
    series_uuid: str,
    client: llm_clients.Client,
    fewshot: str | None = None,
    indication: str = "",
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict:
    """One LLM call per report pair, returning `{matches, unmatched_pred, unmatched_gt,
    validation_fallback, retries}`; none when a side has no findings.

    Retries with a correction prompt on validation failure; once the budget is spent,
    falls back to the individually valid matches of the last usable reply, orphaning the
    rest, and setting `validation_fallback=True`. Raises `ValueError` if no reply was usable:
    there is nothing to fall back on. `indication` adds clinical context.
    """
    input_pred_ids = {f["finding_id"] for f in pred_findings}
    input_gt_ids = {f["finding_id"] for f in gt_findings}
    if not input_pred_ids or not input_gt_ids:
        return {
            "matches": [],
            "unmatched_pred": sorted(input_pred_ids),
            "unmatched_gt": sorted(input_gt_ids),
            "validation_fallback": False,
            "retries": 0,
        }

    pred_id_order = [f["finding_id"] for f in pred_findings]
    errors: list[str] = []
    fallback: dict | None = None
    for attempt in range(max_retries + 1):
        content = llm_clients.call_llm(
            client,
            build_matching_messages(pred_findings, gt_findings, fewshot, errors, indication),
            response_format=MATCHING_SCHEMA,
            timeout=_MATCHING_TIMEOUT_S,
        )
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            errors = [f"Response was not valid JSON: {exc}"]
        else:
            errors = validate_matching_output(parsed, input_pred_ids, input_gt_ids)
            if not errors:
                return {
                    "matches": canonical_order(parsed.get("matches", []), pred_id_order),
                    "unmatched_pred": parsed.get("unmatched_pred", []),
                    "unmatched_gt": parsed.get("unmatched_gt", []),
                    "validation_fallback": False,
                    "retries": attempt,
                }
            fallback = (
                _fallback_match_result(parsed, input_pred_ids, input_gt_ids, pred_id_order, max_retries) or fallback
            )
        logger.warning(
            "[Report %s] Stage 2 attempt %d/%d failed: %s", series_uuid, attempt + 1, max_retries + 1, errors
        )

    if fallback is None:  # an empty fallback would score every finding as an error of the report
        raise ValueError(f"Stage 2 gave no usable reply after {max_retries + 1} attempts")
    logger.error("[Report %s] Stage 2 falls back to the valid matches of the last usable reply", series_uuid)
    return fallback


# ============================================================================
# Dataset-level orchestrator
# ============================================================================


def _matching_config(llm_judge: str, fewshot: str | None, reasoning: str) -> dict[str, object]:
    """The config stamped into each `matching/<series>.json`; a cached file is reused only under the same one."""
    return {
        "judge": llm_judge,
        "fewshot": fewshot,
        "reasoning": reasoning,
        "prompt_hash": prompts.prompt_fingerprint(prompts.PROMPT_MATCHING),
        "fewshot_hash": io.fingerprint(prompts.matching_fewshot_messages(fewshot)),
        "schema_hash": io.fingerprint(MATCHING_SCHEMA),
    }


def _findings_fingerprint(gt_findings: list[dict], pred_findings: list[dict], indication: str) -> str:
    """Hash of the Stage 2 inputs, so findings re-extracted under the same IDs force a re-match."""
    return io.fingerprint({"gt": gt_findings, "pred": pred_findings, "indication": indication})


def _matching_cache_valid(path: Path, stamps: dict[str, object], retry_degraded: bool = False) -> bool:
    """Cached `matching/<series>.json` is valid iff it exists and carries the same stamps.

    With `retry_degraded`, a cached result that fell back is also treated as stale — a
    fallback keeps only the valid subset of matches, so re-asking is worth the cost."""
    cached = io.load_json(path, raise_on_error=False) if path.exists() else None
    if not isinstance(cached, dict) or (retry_degraded and cached.get("validation_fallback")):
        return False
    return all(cached.get(k) == v for k, v in stamps.items())


def match_dataset(
    findings_gt: Mapping[str, list[dict]],
    findings_pred: Mapping[str, list[dict]],
    llm_judge: str,
    fewshot: str | None = None,
    workers: int = 15,
    reasoning: str = "none",
    indications: Mapping[str, str | None] | None = None,
    results_dir: Path | str | None = None,
    max_match_retries: int = DEFAULT_MAX_RETRIES,
    retry_degraded: bool = False,
    client_factory=llm_clients.build_client,
) -> dict[str, dict]:
    """Match every series present on both sides, returned as `{series_uuid: matching}`
    without the failed ones. Findings must already be normalized, as `extract_findings`
    returns them.

    With `results_dir`, each result is written to `matching/<series>.json` and reused by the
    next run as long as it carries the current findings and config stamps. `matching_config.json`
    records the config, by which the `score` command leaves out the matchings of another one.
    `client_factory(model, reasoning) -> Client` overrides construction
    for testing.
    """
    start_time = time.time()
    indications = indications or {}
    results_dir = Path(results_dir) if results_dir else None
    matching_dir = results_dir / constants.MATCHING_DIR if results_dir else None
    shared = sorted(set(findings_gt) & set(findings_pred))
    matching_config = _matching_config(llm_judge, fewshot, reasoning)
    if results_dir:
        io.save_json(matching_config, results_dir / constants.MATCHING_CONFIG_FILE)

    def _stamps(series_uuid: str) -> dict[str, object]:
        fingerprint = _findings_fingerprint(
            findings_gt[series_uuid], findings_pred[series_uuid], indications.get(series_uuid) or ""
        )
        return {"matching_config": matching_config, "findings_fingerprint": fingerprint}

    def _cached(series_uuid: str, retry_degraded: bool) -> bool:
        return matching_dir is not None and _matching_cache_valid(
            matching_dir / f"{series_uuid}.json", _stamps(series_uuid), retry_degraded
        )

    todo = [s for s in shared if not _cached(s, retry_degraded)]
    matchings = {s: io.load_json(matching_dir / f"{s}.json") for s in sorted(set(shared) - set(todo))}

    io.log_stage_banner(
        "MATCHING (Stage 2)",
        [
            ("judge", llm_judge),
            ("output", matching_dir),
            ("fewshot", fewshot),
            ("workers", workers),
            ("reasoning", reasoning),
            ("retries", max_match_retries),
            ("indications", sum(1 for s in shared if indications.get(s))),
        ],
    )
    logger.info("Reports found:     %6d  (gt ∩ pred series)", len(shared))
    logger.info("  • to process:    %6d", len(todo))
    logger.info("  • cached:        %6d", len(matchings))
    client = client_factory(model=llm_judge, reasoning=reasoning) if todo else None

    def _match_one(series_uuid: str) -> dict:
        path = matching_dir / f"{series_uuid}.json" if matching_dir else None
        try:
            result = match_findings(
                findings_pred[series_uuid],
                findings_gt[series_uuid],
                series_uuid,
                client,
                fewshot,
                indications.get(series_uuid) or "",
                max_match_retries,
            )
            if path:
                io.save_json({**result, **_stamps(series_uuid)}, path)
            return result
        except Exception as exc:
            if _cached(series_uuid, retry_degraded=False):  # the fallback `retry_degraded` could not improve
                logger.warning("[Report %s] Keeping the stored fallback, matching failed: %s", series_uuid, exc)
                return io.load_json(path)
            raise

    matched, failures = io.run_per_report(todo, _match_one, workers, "Matching")
    if results_dir:
        io.save_failures(failures, results_dir / constants.FAILED_REPORTS_MATCHING_FILE)

    results = matched.values()
    io.log_stage_summary(
        "MATCHING SUMMARY",
        [
            f"  Reports processed:      {len(matched):6d}",
            f"  Reports failed:         {len(failures):6d}",
            f"  Matched findings:       {sum(len(r['matches']) for r in results):6d}",
            f"  Unmatched (gt side):    {sum(len(r['unmatched_gt']) for r in results):6d}",
            f"  Unmatched (pred side):  {sum(len(r['unmatched_pred']) for r in results):6d}",
            f"  Validation retries:     {sum(r['retries'] for r in results):6d}",
            f"  Validation fallbacks:   {sum(r['validation_fallback'] for r in results):6d}",
            f"RadMatch match complete in {time.time() - start_time:.1f}s",
        ],
    )
    return matchings | matched
