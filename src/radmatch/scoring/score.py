"""Stage 3 — per-pair scoring (`score_pair`), its fan-out over the series
(`score_dataset`) and their aggregation (`summarize_dataset`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from radmatch import constants, io
from radmatch.llm_utils import llm_clients, prompts
from radmatch.matching import inference as matching_inference
from radmatch.scoring import comparators, metrics, text_errors

logger = logging.getLogger(__name__)


# ============================================================================
# Per-pair pipeline
# ============================================================================


# Fields whose value changes should invalidate the Stage 3b cache. Mirrors the
# inputs Stage 3b actually consumes (text + structured attributes referenced by
# comparators). Keep in sync with `text_errors.detect_attribute_errors`.
_FINGERPRINTED_FIELDS: tuple[str, ...] = (
    "text",
    "clinical_status",
    "clinical_significance",
    "laterality",
    "comparison",
    "measurements",
)


def _stage3b_config(judge: str | None, reasoning: str | None, fewshot: str | None) -> dict[str, object]:
    """The judge config folded into the Stage 3b cache fingerprint."""
    return {
        "judge": judge,
        "reasoning": reasoning,
        "fewshot": fewshot,
        "prompt_hash": prompts.prompt_fingerprint(prompts.PROMPT_ATTRIBUTE_ERRORS),
        "fewshot_hash": io.fingerprint(prompts.attribute_errors_fewshot_messages(fewshot)),
        "schema_hash": io.fingerprint(text_errors._ATTRIBUTE_ERRORS_SCHEMA),
        "chunk_size": text_errors._STAGE3B_CHUNK_SIZE,
    }


def _fingerprint_matched_findings(
    matches: Sequence[dict],
    pred_by_id: dict[str, dict],
    gt_by_id: dict[str, dict],
    indication: str = "",
    *,
    stage3b_config: Mapping[str, object],
) -> str:
    """Hash of everything Stage 3b sees, so the cache invalidates on re-extracted
    findings, a changed indication, or a different judge / fewshot / reasoning.
    """
    payload = {
        "indication": indication,
        "stage3b_config": dict(stage3b_config),
        "pairs": [
            {
                "pred_id": m["pred_id"],
                "gt_id": m["gt_id"],
                "pred": {k: pred_by_id[m["pred_id"]].get(k) for k in _FINGERPRINTED_FIELDS},
                "gt": {k: gt_by_id[m["gt_id"]].get(k) for k in _FINGERPRINTED_FIELDS},
            }
            for m in matches
        ],
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _load_cached_text_errors(
    output_dir: Path | None,
    series_uuid: str,
    matches: list[dict],
    findings_fingerprint: str,
) -> list[list[dict]] | None:
    """Return cached Stage 3b text errors if the on-disk match list still aligns.

    Returns None when there's no cache, the cache can't be read, the cached
    match list differs from `matches`, or the matched-finding payload
    fingerprint has changed since the cache was written (in which case
    rerunning the LLM is safer than reusing stale per-pair errors).
    """
    if output_dir is None:
        return None
    cached_path = output_dir / constants.ATTRIBUTE_ERRORS_DIR / f"{series_uuid}.json"
    if not cached_path.exists():
        return None
    cached = io.load_json(cached_path, raise_on_error=False)
    if not isinstance(cached, dict):
        return None
    cached_matches = cached.get("matches") or []
    if [(m.get("pred_id"), m.get("gt_id")) for m in cached_matches] != [(m["pred_id"], m["gt_id"]) for m in matches]:
        logger.info("[Report %s] Cached attribute_errors no longer aligns with matches; recomputing", series_uuid)
        return None
    if cached.get("findings_fingerprint") != findings_fingerprint:
        logger.info(
            "[Report %s] Cached attribute_errors built from different finding payloads; recomputing", series_uuid
        )
        return None
    errors = cached.get("text_errors_per_pair")
    if not isinstance(errors, list) or len(errors) != len(matches):
        return None
    return errors


def build_per_report_summary(
    muc_records: Sequence[dict],
    unmatched_pred: Sequence[dict],
    unmatched_gt: Sequence[dict],
    series_uuid: str,
) -> dict:
    """Per-report summary, keyed identically to `metrics_summary.json` minus the
    aggregate-only fields.
    """
    counts = metrics.effective_muc_counts(muc_records, n_spu=len(unmatched_pred), n_mis=len(unmatched_gt))
    distinct_matched_preds, distinct_matched_gts = metrics.count_distinct_findings(muc_records)
    return {
        "metadata": {
            "series_uuid": series_uuid,
            "total_gt_findings": distinct_matched_gts + counts["MIS"],
            "total_pred_findings": distinct_matched_preds + counts["SPU"],
        },
        "tiers": _tiers_block(muc_records, unmatched_pred, unmatched_gt),
        "muc_counts": counts,
        "attribute_breakdown": metrics.compute_attribute_breakdown(muc_records),
    }


def score_pair(
    matching_output: dict,
    findings_pred: list[dict],
    findings_gt: list[dict],
    series_uuid: str,
    client: llm_clients.Client,
    fewshot: str | None = None,
    indication: str = "",
    max_retries: int = text_errors.DEFAULT_MAX_RETRIES,
    output_dir: Path | None = None,
) -> dict:
    """Stage 3a + 3b + 3c for one report pair.

    Findings must already be normalised — pass raw ones through
    `finding_extraction.extract_utils.validate_and_normalize_finding` first.
    `indication` is injected into the Stage 3b prompt and folded into the cache
    fingerprint. Returns `{series_uuid, muc_records, unmatched_pred (SPU),
    unmatched_gt (MIS), matching, summary}`, and writes `attribute_errors/` +
    `per_report_metrics/` when `output_dir` is set.
    """
    pred_by_id = {f["finding_id"]: f for f in findings_pred}
    gt_by_id = {f["finding_id"]: f for f in findings_gt}
    matches = matching_output["matches"]

    sized_preds_per_gt: dict[str, set[str]] = {}
    for m in matches:
        if any(x.get("category") == "size" for x in pred_by_id[m["pred_id"]].get("measurements") or []):
            sized_preds_per_gt.setdefault(m["gt_id"], set()).add(m["pred_id"])

    def abnormal_side(findings: list[dict]) -> str | None:
        return comparators.side_union(f.get("laterality") for f in findings if f.get("clinical_status") == "abnormal")

    structured_per_pair: list[list[dict]] = [
        comparators.compute_structured_errors(
            pred_by_id[m["pred_id"]],
            gt_by_id[m["gt_id"]],
            size_given_elsewhere=bool(sized_preds_per_gt.get(m["gt_id"], set()) - {m["pred_id"]}),
            group_sides=(
                abnormal_side([pred_by_id[i] for i in group_preds]),
                abnormal_side([gt_by_id[i] for i in group_gts]),
            ),
        )
        for m, (group_preds, group_gts) in zip(matches, text_errors.match_groups(matches))
    ]
    stage3b_config = _stage3b_config(client.model, client.reasoning, fewshot)
    findings_fingerprint = _fingerprint_matched_findings(
        matches, pred_by_id, gt_by_id, indication, stage3b_config=stage3b_config
    )
    # Stage 3b — resume from cache when the on-disk matches AND the matched-finding payloads still align.
    text_per_pair = _load_cached_text_errors(output_dir, series_uuid, matches, findings_fingerprint)
    if text_per_pair is None:
        text_per_pair = text_errors.detect_attribute_errors(
            matches=matches,
            findings_pred=pred_by_id,
            findings_gt=gt_by_id,
            series_uuid=series_uuid,
            client=client,
            fewshot=fewshot,
            indication=indication,
            max_retries=max_retries,
        )

    muc_records: list[dict] = [
        metrics.build_muc_record(
            match=m,
            pred_finding=pred_by_id[m["pred_id"]],
            gt_finding=gt_by_id[m["gt_id"]],
            structured_errors=structured_per_pair[i],
            text_errors=text_per_pair[i],
        )
        for i, m in enumerate(matches)
    ]
    # Fail loud rather than silently dropping IDs the matching file references
    # but the loaded findings no longer contain: a stale cached matching artifact
    # would otherwise produce inflated per-report metrics (missing SPU/MIS).
    stale_pred = [pid for pid in matching_output["unmatched_pred"] if pid not in pred_by_id]
    stale_gt = [gid for gid in matching_output["unmatched_gt"] if gid not in gt_by_id]
    if stale_pred or stale_gt:
        raise ValueError(
            f"Matching file for series '{series_uuid}' references unknown finding IDs — "
            f"likely stale cache. Re-run Stage 2 against the current findings. "
            f"unmatched_pred unknowns: {stale_pred}; unmatched_gt unknowns: {stale_gt}"
        )
    unmatched_pred = [pred_by_id[pid] for pid in matching_output["unmatched_pred"]]
    unmatched_gt = [gt_by_id[gid] for gid in matching_output["unmatched_gt"]]
    summary = build_per_report_summary(muc_records, unmatched_pred, unmatched_gt, series_uuid=series_uuid)

    if output_dir is not None:
        attr_dir = output_dir / constants.ATTRIBUTE_ERRORS_DIR
        attr_dir.mkdir(parents=True, exist_ok=True)
        io.save_json(
            {
                "matches": matches,
                "findings_fingerprint": findings_fingerprint,
                "structured_errors_per_pair": structured_per_pair,
                "text_errors_per_pair": text_per_pair,
                "muc_records": muc_records,
            },
            attr_dir / f"{series_uuid}.json",
        )
        per_report_dir = output_dir / constants.PER_REPORT_METRICS_DIR
        per_report_dir.mkdir(parents=True, exist_ok=True)
        io.save_json(summary, per_report_dir / f"{series_uuid}.json")

    return {
        "series_uuid": series_uuid,
        "muc_records": muc_records,
        "unmatched_pred": unmatched_pred,
        "unmatched_gt": unmatched_gt,
        "matching": matching_output,
        "summary": summary,
    }


def _fmt_rate(value: float | None) -> str:
    """Format a recall / precision (``None`` on an empty pool) for the SCORING SUMMARY."""
    return f"{value:.3f}" if isinstance(value, (int, float)) else "n/a"


def _tier_table_lines(tiers: dict[str, dict]) -> list[str]:
    """One aligned row per tier for the SCORING SUMMARY, then a two-line legend."""
    lines = [f"  {'tier':<16}{'ER':>7}{'FN':>8}{'FP':>8}{'errors/finding':>17}   {'Rec':<21}Prec"]
    for name, t in tiers.items():
        recall = f"{_fmt_rate(t['recall'])} ({t['recall_hits']}/{t['gt_total']})"
        precision = f"{_fmt_rate(t['precision'])} ({t['precision_hits']}/{t['pred_total']})"
        label = f"{name} ({constants.ERROR_TIER_PREFIX[name]})"
        lines.append(
            f"  {label:<16}{t['errors_per_report']:>7.3f}{t['fn_per_report']:>8.3f}"
            f"{t['fp_per_report']:>8.3f}{t['errors_per_finding']:>17.3f}   {recall:<21}{precision}"
        )
    tier_defs = ", ".join(f"{constants.ERROR_TIER_PREFIX[n]} = {'+'.join(t['significance'])}" for n, t in tiers.items())
    lines += [
        f"  {tier_defs}. ER = FN + FP: errors per report (aER = aFN + aFP, ...).",
        "  FN: reference findings of the tier missed or contradicted. FP: claims of the tier the reference lacks.",
    ]
    return lines


# ============================================================================
# Dataset-level aggregation helpers
# ============================================================================


def _tiers_block(
    records: Sequence[dict],
    unmatched_pred: Sequence[dict],
    unmatched_gt: Sequence[dict],
    n_reports: int | None = None,
) -> dict[str, dict]:
    """The `tiers` output block: `compute_tier_metrics` for each of `constants.ERROR_TIERS`,
    plus `errors` / `fn` / `fp` per report when `n_reports` is given (dataset level).
    """
    tiers = {}
    for name, pool in constants.ERROR_TIERS.items():
        tier = metrics.compute_tier_metrics(
            records, unmatched_pred=unmatched_pred, unmatched_gt=unmatched_gt, significance_pool=pool
        )
        if n_reports is not None:
            per_report = {f"{k}_per_report": tier[f"{k}_total"] / n_reports for k in ("errors", "fn", "fp")}
            tier = {"significance": tier.pop("significance"), **per_report, **tier}
        tiers[name] = tier
    return tiers


def _bucket_metrics(records: Sequence[dict], unmatched_pred: Sequence[dict], unmatched_gt: Sequence[dict]) -> dict:
    """MUC counts + per-tier metrics for one subset of records."""
    return {
        "muc_counts": metrics.effective_muc_counts(records, n_spu=len(unmatched_pred), n_mis=len(unmatched_gt)),
        "tiers": _tiers_block(records, unmatched_pred, unmatched_gt),
    }


def _compute_subset_metrics(per_report: list[dict]) -> dict[str, dict]:
    """Compute effective MUC counts + per-tier metrics on each subset.

    Subset membership uses GT side for matched / MIS records; pred side for SPU.
    """
    buckets: dict[str, dict[str, list]] = {
        s: {"records": [], "unmatched_pred": [], "unmatched_gt": []} for s in constants.SUBSETS
    }
    for report in per_report:
        for r in report["muc_records"]:
            for s in r.get("gt_subsets", []):
                buckets[s]["records"].append(r)
        for f in report["unmatched_pred"]:
            for s in metrics.assign_subsets(f):
                buckets[s]["unmatched_pred"].append(f)
        for f in report["unmatched_gt"]:
            for s in metrics.assign_subsets(f):
                buckets[s]["unmatched_gt"].append(f)
    return {s: _bucket_metrics(b["records"], b["unmatched_pred"], b["unmatched_gt"]) for s, b in buckets.items()}


# ============================================================================
# Dataset-level entry points
# ============================================================================


def score_dataset(
    findings_gt: Mapping[str, list[dict]],
    findings_pred: Mapping[str, list[dict]],
    matchings: Mapping[str, dict],
    llm_judge: str,
    fewshot: str | None = None,
    workers: int = 15,
    reasoning: str = "none",
    indications: Mapping[str, str | None] | None = None,
    results_dir: Path | str | None = None,
    max_score_retries: int = text_errors.DEFAULT_MAX_RETRIES,
    client_factory=llm_clients.build_client,
) -> dict[str, dict]:
    """`score_pair` on every series with a matching, returned as `{series_uuid: result}`
    without the failed ones. A failing pair is logged, not fatal. A matching stamped with other
    findings or another indication than those given fails.

    With `results_dir`, the per-report outputs are written there and Stage 3b is reused by
    the next run while its inputs are unchanged.
    `client_factory(model, reasoning) -> Client` overrides construction
    for testing.
    """
    indications = indications or {}
    results_dir = Path(results_dir) if results_dir else None
    shared = sorted(set(findings_gt) & set(findings_pred) & set(matchings))

    io.log_stage_banner(
        "SCORING (Stage 3)",
        [
            ("judge", llm_judge),
            ("output", results_dir),
            ("fewshot", fewshot),
            ("workers", workers),
            ("reasoning", reasoning),
            ("retries", max_score_retries),
            ("indications", sum(1 for s in shared if indications.get(s))),
        ],
    )

    logger.info("Reports to score:  %6d  (gt ∩ pred ∩ matching)", len(shared))
    client = client_factory(model=llm_judge, reasoning=reasoning)

    def _score_one(series_uuid: str) -> dict:
        stamp = matchings[series_uuid].get("findings_fingerprint")
        if stamp is not None and stamp != matching_inference._findings_fingerprint(
            findings_gt[series_uuid], findings_pred[series_uuid], indications.get(series_uuid) or ""
        ):
            raise ValueError(
                "The matching was made from other findings or another indication: "
                "run `radmatch match` again, with the same `--indications` as `score`."
            )
        pair = score_pair(
            matchings[series_uuid],
            findings_pred[series_uuid],
            findings_gt[series_uuid],
            series_uuid,
            client,
            fewshot,
            indications.get(series_uuid) or "",
            max_score_retries,
            results_dir,
        )
        gt_by_id = {f["finding_id"]: f for f in findings_gt[series_uuid]}
        for r in pair["muc_records"]:
            r["gt_subsets"] = metrics.assign_subsets(gt_by_id[r["gt_id"]])
            # Series-tag records so the per-GT dedup does not merge reports that reuse a `gt_id`.
            r["series_uuid"] = series_uuid
        return pair

    scored, failures = io.run_per_report(shared, _score_one, workers, "Scoring")
    if results_dir:
        io.save_failures(failures, results_dir / constants.FAILED_REPORTS_SCORING_FILE)
    return scored


def summarize_dataset(
    scored: Mapping[str, dict],
    requested: Iterable[str],
    llm_judge: str,
    fewshot: str | None = None,
    start_time: float | None = None,
    results_dir: Path | str | None = None,
) -> dict:
    """Aggregate the results of `score_dataset`; with `results_dir`, write `metrics_summary.json`
    and drop the `per_report_metrics/` an earlier run left for the failed reports.

    The `requested` series left unscored, whichever stage lost them, are listed in
    `metadata.failed_reports`; those scored on a Stage 2 fallback in
    `metadata.degraded_reports`. `start_time` is when the run began, for `metadata.runtime`.
    Raises if no report was scored, leaving the files of an earlier run as they are.
    """
    results_dir = Path(results_dir) if results_dir else None
    per_report = [scored[s] for s in sorted(scored)]
    failed_reports = sorted(set(requested) - set(scored))
    if not scored:
        raise RuntimeError(f"None of the {len(failed_reports)} report(s) could be scored; see the logs above.")
    degraded_reports = sorted(s for s, pair in scored.items() if pair["matching"].get("validation_fallback"))

    all_records = [r for report in per_report for r in report["muc_records"]]
    all_u_pred = [f for report in per_report for f in report["unmatched_pred"]]
    all_u_gt = [f for report in per_report for f in report["unmatched_gt"]]

    muc_counts = metrics.effective_muc_counts(all_records, n_spu=len(all_u_pred), n_mis=len(all_u_gt))
    attribute_breakdown = metrics.compute_attribute_breakdown(all_records)
    tiers = _tiers_block(all_records, all_u_pred, all_u_gt, n_reports=len(per_report))
    # Distinct-finding totals keep the partition clean under N:N matching.
    distinct_matched_preds, distinct_matched_gts = metrics.count_distinct_findings(all_records)

    # Token usage + USD cost accumulated across every LLM stage in this process
    # (the full extract→match→score pipeline for an `evaluate` invocation).
    token = llm_clients.token_report()
    summary = {
        "metadata": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "radmatch_version": version("radmatch"),
            "llm_judge": llm_judge,
            "fewshot": fewshot,
            "n_reports": len(per_report),
            "n_failed_reports": len(failed_reports),
            "failed_reports": failed_reports,
            "degraded_reports": degraded_reports,
            "total_gt_findings": distinct_matched_gts + muc_counts["MIS"],
            "total_pred_findings": distinct_matched_preds + muc_counts["SPU"],
            "runtime": round(time.time() - start_time, 2) if start_time is not None else None,
            "token_usage": token["token_usage"],
            "token_cost": token["token_cost"],
        },
        "tiers": tiers,
        "muc_counts": muc_counts,
        "attribute_breakdown": attribute_breakdown,
        "subsets": _compute_subset_metrics(per_report),
    }

    failed = f", {len(failed_reports)} failed (see logs above)" if failed_reports else ""
    degraded = f", {len(degraded_reports)} on a partial matching" if degraded_reports else ""
    summary_lines = [
        f"  Reports     {len(per_report)} scored{degraded}{failed}",
        f"  Findings    {summary['metadata']['total_gt_findings']} GT, "
        f"{summary['metadata']['total_pred_findings']} pred",
        "  MUC counts  " + "  ".join(f"{c} {muc_counts[c]}" for c in constants.MUC_CATEGORIES),
        "",
        *_tier_table_lines(tiers),
    ]
    if results_dir:
        for series_uuid in failed_reports:
            (results_dir / constants.PER_REPORT_METRICS_DIR / f"{series_uuid}.json").unlink(missing_ok=True)
        io.save_json(summary, results_dir / constants.SUMMARY_FILE)
        summary_lines += ["", f"  Summary written to: {results_dir / constants.SUMMARY_FILE}"]
    io.log_stage_summary("SCORING SUMMARY", summary_lines)
    return summary
