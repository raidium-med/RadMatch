"""Chained Stage 1 → 2 → 3 orchestration: `evaluate`."""

from __future__ import annotations

import functools
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence, TypeVar

from radmatch import constants, io
from radmatch.finding_extraction.inference import extract_findings
from radmatch.indication_extraction import inference as indication_extraction
from radmatch.llm_utils import prompts
from radmatch.llm_utils.llm_clients import assert_credentials_for, build_client, is_local, reset_token_usage
from radmatch.matching import inference as matching_inference
from radmatch.matching.inference import match_dataset
from radmatch.scoring import text_errors
from radmatch.scoring.score import score_dataset, summarize_dataset

if TYPE_CHECKING:
    from os import PathLike

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _by_series(name: str, values: Sequence[T] | Mapping[str, T], predictions: Sequence | Mapping) -> dict[str, T]:
    """An `evaluate` input as `{series_uuid: value}`; the ids of a list are its positions."""
    if isinstance(values, str):
        raise ValueError(f"`{name}` must be a list or a dictionary of reports, not a single string.")
    if isinstance(values, Mapping) != isinstance(predictions, Mapping):
        raise ValueError(f"`{name}` and `predictions` must be both lists or both dictionaries.")
    if isinstance(values, Mapping):
        for series_uuid in values:
            if not isinstance(series_uuid, str) or not series_uuid or Path(series_uuid).name != series_uuid:
                raise ValueError(f"`{name}`: the id {series_uuid!r} must be a string that can name a file.")
        return dict(values)
    if len(values) != len(predictions):
        raise ValueError(f"`{name}` and `predictions` must be of equal length.")
    return {str(i): value for i, value in enumerate(values)}


def _texts(name: str, values: Sequence | Mapping, predictions: Sequence | Mapping) -> dict[str, str | None]:
    texts = _by_series(name, values, predictions)
    for series_uuid, text in texts.items():
        if text is not None and not isinstance(text, str):
            raise ValueError(f"`{name}`: report {series_uuid!r} must be a string, or None for a missing report.")
    return {s: None if text is None else text.strip() for s, text in texts.items()}


def evaluate(
    references: Sequence[str | None] | Mapping[str, str | None] | None,
    predictions: Sequence[str | None] | Mapping[str, str | None],
    *,
    fewshot: str | None,
    indications: Sequence[str | None] | Mapping[str, str | None] | None = None,
    extract_indications: bool = False,
    findings_gt: Sequence[list[dict]] | Mapping[str, list[dict]] | None = None,
    llm_judge: str = constants.DEFAULT_MODEL,
    llm_extractor: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    output_dir: PathLike[str] | str | None = None,
    workers: int = 15,
    reasoning: str = "none",
    max_match_retries: int = matching_inference.DEFAULT_MAX_RETRIES,
    max_score_retries: int = text_errors.DEFAULT_MAX_RETRIES,
    retry_passes: int = 3,
    retry_degraded: bool = False,
    client_factory=None,
) -> dict:
    """Score predicted reports against their references: Stage 1 → 2 → 3, then the aggregation.

    The inputs are lists aligned by position or dictionaries keyed by report id. An empty
    prediction misses every reference finding; an empty reference cannot be scored, nor can a
    reference whose prediction is `None` or absent: it is listed as failed.
    `findings_gt` replaces the extraction of the references, which are then optional.

    `fewshot` has no default because the right bundle depends on the modality and anatomy
    of the reports (e.g. `"chest-xr"`); `None` explicitly asks for zero-shot prompts.

    `indications` are injected into every LLM stage. `extract_indications` reads them from
    the references instead (from the predictions without references), at one more LLM call
    per report, and a report whose extraction fails is not scored — the two are mutually
    exclusive.

    `llm_extractor` defaults to `llm_judge`. `base_url` and `api_key` address the
    OpenAI-compatible server of the `local:` models, in place of `RADMATCH_LOCAL_BASE_URL` /
    `RADMATCH_LOCAL_API_KEY`; a hosted model next to a local one keeps its own endpoint.

    With `output_dir`, every intermediate output is written to `radmatch_results/` in it and a
    rerun skips what is already there; by default nothing is written.

    `max_match_retries` is the extra attempts Stage 2 makes on a malformed reply before
    falling back to its valid subset; `max_score_retries` the extra attempts per Stage 3b
    chunk before splitting it. Both are outside the cache fingerprints, so raising them
    does not invalidate existing results.

    `retry_passes` runs the chain up to that many times, each pass on the reports not scored
    yet, whichever stage lost them. It stops early once nothing is missing, or once a pass
    recovers nothing. `retry_degraded` re-matches the reports whose Stage 2 *fell back* in an
    earlier run: a fallback is valid cached output, so without this it is never retried.

    `client_factory(model, reasoning) -> Client` overrides construction in
    every stage and skips the up-front credential check.

    Returns the `metrics_summary.json` content plus `per_report`, a list or dictionary like
    the inputs, with every id of the references and predictions: the content of each
    `per_report_metrics/<id>.json`, or `None` for a report that could not be scored, also
    listed in `metadata.failed_reports`. Raises if no report could be scored.
    """
    if references is None and findings_gt is None:
        raise ValueError("Either `references` or `findings_gt` must be provided.")
    if indications is not None and extract_indications:
        raise ValueError("`indications` and `extract_indications` are mutually exclusive.")
    if not len(predictions):
        raise ValueError("`predictions` is empty.")
    pred = _texts("predictions", predictions, predictions)
    gt = None if references is None else _texts("references", references, predictions)
    if findings_gt is not None:
        findings_gt = _by_series("findings_gt", findings_gt, predictions)
    if indications is not None:
        indications = _texts("indications", indications, predictions)
    pred = io.add_missing_predictions(pred, gt if findings_gt is None else findings_gt)
    if indications and not indications.keys() & pred.keys():
        raise ValueError("No id of `indications` is the id of a report.")

    llm_extractor = llm_extractor or llm_judge
    if client_factory is None:
        if (base_url or api_key) and not (is_local(llm_extractor) or is_local(llm_judge)):
            raise ValueError("`base_url` and `api_key` only apply to a `local:` model.")
        assert_credentials_for(llm_extractor, llm_judge, base_url=base_url)
        client_factory = functools.partial(build_client, base_url=base_url, api_key=api_key)
    for build_fewshot in (
        prompts.extraction_fewshot_messages,
        prompts.matching_fewshot_messages,
        prompts.attribute_errors_fewshot_messages,
    ):
        build_fewshot(fewshot)  # cached; a bad bundle fails here, before any LLM call
    reset_token_usage()
    start_time = time.time()
    results_dir = Path(output_dir) / constants.RESULTS_DIR if output_dir else None
    if extract_indications:
        indications = {}
    llm_options = {"workers": workers, "reasoning": reasoning, "client_factory": client_factory}
    common = {**llm_options, "fewshot": fewshot, "indications": indications, "results_dir": results_dir}

    # Stop as soon as a retry pass recovers nothing: a report failing for a deterministic
    # reason (unreadable file, a prompt the judge always mangles) would otherwise re-pay
    # LLM cost on every remaining pass.
    scored: dict[str, dict] = {}
    missing = pred
    for pass_index in range(1, max(1, retry_passes) + 1):
        if pass_index > 1:
            logger.info("Retry pass %d/%d — %d report(s) still missing", pass_index, retry_passes, len(missing))
        ready = missing
        if extract_indications:
            sources = pred if gt is None else gt
            indications.update(
                indication_extraction.extract_indications(
                    {s: sources.get(s) for s, text in missing.items() if text is not None and s not in indications},
                    llm_extractor,
                    output_dir=results_dir / constants.INDICATIONS_DIR if results_dir else None,
                    **llm_options,
                )
            )
            ready = {s: text for s, text in missing.items() if text is None or s in indications}
        pass_gt, pass_pred = extract_findings(gt, ready, llm_extractor, findings_gt=findings_gt, **common)
        matchings = match_dataset(
            pass_gt,
            pass_pred,
            llm_judge,
            max_match_retries=max_match_retries,
            retry_degraded=retry_degraded,
            **common,
        )
        recovered = score_dataset(
            pass_gt, pass_pred, matchings, llm_judge, max_score_retries=max_score_retries, **common
        )
        scored |= recovered
        missing = {s: text for s, text in pred.items() if s not in scored}
        if all(text is None for text in missing.values()):  # nothing left that a retry could recover
            break
        if pass_index > 1 and not recovered:
            logger.warning(
                "Retry pass %d recovered nothing (%d still missing); stopping early.", pass_index, len(missing)
            )
            break

    summary = summarize_dataset(
        scored, pred, llm_judge, fewshot=fewshot, start_time=start_time, results_dir=results_dir
    )
    if missing:
        logger.warning(
            "Coverage: %d of %d input reports could not be scored and are excluded from the metrics "
            "(listed in `metadata.failed_reports`).",
            len(missing),
            len(pred),
        )

    per_report = {s: scored[s]["summary"] if s in scored else None for s in pred}
    return {**summary, "per_report": per_report if isinstance(predictions, Mapping) else list(per_report.values())}
