#!/usr/bin/env python3
"""`radmatch` subcommands — one per stage, plus `evaluate` and the optional
`extract_indications` preprocessor.

Stages hand off on disk: `findings_{gt,pred}/<series>.json` → `matching/<series>.json`
→ `attribute_errors/<series>.json` + `metrics_summary.json`, so each is independently
runnable. Handlers here read those files and call the Python API.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import radmatch
from radmatch import constants, io
from radmatch.finding_extraction.extract_utils import load_findings
from radmatch.matching import inference as matching_inference
from radmatch.scoring import text_errors

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)


# ============================================================================
# Handlers — one per subcommand. Thin Namespace → public API adapters.
# ============================================================================


def _stage1_inputs(args: argparse.Namespace) -> dict[str, dict | None]:
    """The `references`, `predictions`, `findings_gt` and `indications` directories, read as dictionaries."""
    findings_gt = io.load_json_dir(Path(args.findings_gt)) if args.findings_gt else None
    if args.findings_gt and not findings_gt:
        raise ValueError(f"No .json files found in {args.findings_gt}")
    references = io.load_texts(Path(args.reports_gt)) if args.reports_gt else None
    predictions = io.load_texts(Path(args.reports_pred))
    if args.limit:
        predictions = dict(list(predictions.items())[: args.limit])
        references = references and {s: text for s, text in references.items() if s in predictions}
        findings_gt = findings_gt and {s: findings for s, findings in findings_gt.items() if s in predictions}
    return {
        "references": references,
        "predictions": predictions,
        "findings_gt": findings_gt,
        "indications": io.load_texts(Path(args.indications)) if args.indications else None,
    }


def _stage1_outputs(results_dir: Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    findings_gt = load_findings(results_dir / constants.FINDINGS_GT_DIR)
    findings_pred = load_findings(results_dir / constants.FINDINGS_PRED_DIR)
    if not findings_gt or not findings_pred:
        raise ValueError(f"No Stage 1 findings in {results_dir}: run `radmatch extract_findings` first.")
    return findings_gt, findings_pred


def handle_extract_findings(args: argparse.Namespace) -> None:
    inputs = _stage1_inputs(args)
    inputs["predictions"] = io.add_missing_predictions(
        inputs["predictions"], inputs["findings_gt"] or inputs["references"] or {}
    )
    _, findings_pred = radmatch.extract_findings(
        **inputs,
        llm_extractor=args.llm_extractor,
        fewshot=args.fewshot,
        workers=args.workers,
        reasoning=args.reasoning,
        results_dir=Path(args.output_dir) / constants.RESULTS_DIR,
    )
    if not findings_pred:
        raise RuntimeError("No report could be extracted; see the logs above.")


def handle_match(args: argparse.Namespace) -> None:
    results_dir = Path(args.output_dir) / constants.RESULTS_DIR
    matchings = radmatch.match_dataset(
        *_stage1_outputs(results_dir),
        llm_judge=args.llm_judge,
        fewshot=args.fewshot,
        workers=args.workers,
        reasoning=args.reasoning,
        indications=io.load_texts(Path(args.indications)) if args.indications else None,
        results_dir=results_dir,
        max_match_retries=args.max_match_retries,
        retry_degraded=args.retry_degraded,
    )
    if not matchings:
        raise RuntimeError("No report could be matched; see the logs above.")


def handle_score(args: argparse.Namespace) -> None:
    start_time = time.time()
    results_dir = Path(args.output_dir) / constants.RESULTS_DIR
    findings_gt, findings_pred = _stage1_outputs(results_dir)
    matchings = io.load_json_dir(results_dir / constants.MATCHING_DIR)
    config_path = results_dir / constants.MATCHING_CONFIG_FILE
    if config_path.exists():
        config = io.load_json(config_path)
        n_stored = len(matchings)
        matchings = {s: matching for s, matching in matchings.items() if matching.get("matching_config") == config}
        if len(matchings) < n_stored:
            logger.warning(
                "%d matching(s) not made with the config of the last `radmatch match` are left out",
                n_stored - len(matchings),
            )
    if not matchings:
        raise ValueError(f"No Stage 2 matchings in {results_dir}: run `radmatch match` first.")
    scored = radmatch.score_dataset(
        findings_gt,
        findings_pred,
        matchings,
        llm_judge=args.llm_judge,
        fewshot=args.fewshot,
        workers=args.workers,
        reasoning=args.reasoning,
        indications=io.load_texts(Path(args.indications)) if args.indications else None,
        results_dir=results_dir,
        max_score_retries=args.max_score_retries,
    )
    radmatch.summarize_dataset(
        scored,
        {
            path.stem
            for name in (constants.REPORTS_GT_DIR, constants.REPORTS_PRED_DIR)
            for path in (results_dir / name).glob("*.txt")
        }
        | set(findings_gt)
        | set(findings_pred),
        llm_judge=args.llm_judge,
        fewshot=args.fewshot,
        start_time=start_time,
        results_dir=results_dir,
    )


def handle_evaluate(args: argparse.Namespace) -> None:
    radmatch.evaluate(
        **_stage1_inputs(args),
        fewshot=args.fewshot,
        extract_indications=args.extract_indications,
        llm_judge=args.llm_judge,
        llm_extractor=args.llm_extractor,
        output_dir=args.output_dir,
        workers=args.workers,
        reasoning=args.reasoning,
        max_match_retries=args.max_match_retries,
        max_score_retries=args.max_score_retries,
        retry_passes=args.retry_passes,
        retry_degraded=args.retry_degraded,
    )


def handle_extract_indications(args: argparse.Namespace) -> None:
    indications = radmatch.extract_indications(
        io.load_texts(Path(args.reports)),
        llm_extractor=args.llm_extractor,
        workers=args.workers,
        reasoning=args.reasoning,
        output_dir=Path(args.output_dir),
    )
    if not indications:
        raise RuntimeError("No indication could be extracted; see the logs above.")


# ============================================================================
# Argparse wiring
# ============================================================================


def _positive_int(value: str) -> int:
    if int(value) < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return int(value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="radmatch",
        description="Radiology report generation evaluation pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline (Stage 1 → 2 → 3)
  radmatch evaluate \\
    --reports-gt /path/to/gt --reports-pred /path/to/pred \\
    --output-dir /path/to/output --workers 64 --fewshot chest-ct

  # Or one stage at a time, reusing the previous stage's output
  radmatch extract_findings --reports-gt ... --reports-pred ... --output-dir ... --fewshot chest-ct
  radmatch match --output-dir /path/to/output --fewshot chest-ct
  radmatch score --output-dir /path/to/output --fewshot chest-ct
        """,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {radmatch.__version__}")
    sub = parser.add_subparsers(dest="command", required=True, help="Command to execute")

    extract = sub.add_parser("extract_findings", help="Stage 1 — extract findings from reports")
    match = sub.add_parser("match", help="Stage 2 — match predicted vs ground-truth findings")
    score = sub.add_parser("score", help="Stage 3 — score the alignment produced by Stage 2")
    evaluate = sub.add_parser("evaluate", help="Run full pipeline: extract → match → score")
    indications = sub.add_parser(
        "extract_indications",
        help="Optional preprocessor — extract study indications from reports into per-series .txt files",
    )
    extract.set_defaults(func=handle_extract_findings)
    match.set_defaults(func=handle_match)
    score.set_defaults(func=handle_score)
    evaluate.set_defaults(func=handle_evaluate)
    indications.set_defaults(func=handle_extract_indications)

    for command in (extract, evaluate):
        command.add_argument("--reports-gt", help="Directory containing ground truth report .txt files")
        command.add_argument("--reports-pred", required=True, help="Directory containing predicted report .txt files")
        command.add_argument(
            "--findings-gt",
            help="Path to existing ground truth findings directory to adapt (alternative to --reports-gt)",
        )
        command.add_argument(
            "--limit", type=_positive_int, help="Process the first N predicted reports only, to try a setup"
        )
    indications.add_argument("--reports", required=True, help="Directory of report .txt files")
    indications.add_argument("--output-dir", required=True, help="Directory to write the indication .txt files into")

    for command in (extract, match, score, evaluate):
        command.add_argument("--output-dir", required=True, help="Output directory, the same for every stage of a run")
        command.add_argument(
            "--fewshot", help="Few-shot bundle of the modality and anatomy, e.g. chest-ct (default: zero-shot)"
        )
        command.add_argument(
            "--indications",
            help=(
                "Optional directory of per-series indication .txt files "
                "(typically produced by `radmatch extract_indications`). When supplied, the "
                "indication is injected as context into every LLM stage. Pass the same one to every "
                "stage of a run."
            ),
        )
    for command in (extract, indications):
        command.add_argument(
            "--llm-extractor",
            default=constants.DEFAULT_MODEL,
            help="LLM model name for the extraction (default: %(default)s)",
        )
    evaluate.add_argument("--llm-extractor", help="LLM model name for the extraction (default: the judge)")
    for command in (match, score, evaluate):
        command.add_argument(
            "--llm-judge", default=constants.DEFAULT_MODEL, help="LLM model name for the judge (default: %(default)s)"
        )
    for command in (extract, match, score, evaluate, indications):
        command.add_argument(
            "--workers", type=int, default=15, help="Number of concurrent workers (default: %(default)s)"
        )
        command.add_argument(
            "--reasoning",
            choices=["none", "low", "medium", "high"],
            default="none",
            help="Reasoning effort for LLM models (default: %(default)s)",
        )
        command.add_argument("--debug", action="store_true", help="Log the traceback of every error")

    for command in (match, evaluate):
        command.add_argument(
            "--max-match-retries",
            type=int,
            default=matching_inference.DEFAULT_MAX_RETRIES,
            help=(
                "Extra Stage 2 attempts on a malformed matching reply before falling back to "
                "the valid subset (default: %(default)s)"
            ),
        )
        command.add_argument(
            "--retry-degraded",
            action="store_true",
            help=(
                "Re-match reports whose cached Stage 2 result fell back to the valid subset "
                "of its matches (default: reuse them)"
            ),
        )
    for command in (score, evaluate):
        command.add_argument(
            "--max-score-retries",
            type=int,
            default=text_errors.DEFAULT_MAX_RETRIES,
            help=(
                "Extra attempts per Stage 3b chunk on a malformed attribute-errors reply before "
                "splitting the chunk (default: %(default)s)"
            ),
        )
    evaluate.add_argument(
        "--extract-indications",
        action="store_true",
        help=(
            "Auto-extract study indications before Stage 1 and use them as context "
            "(written to <output-dir>/radmatch_results/indications/). Mutually "
            "exclusive with --indications."
        ),
    )
    evaluate.add_argument(
        "--retry-passes",
        type=int,
        default=3,
        help=(
            "Run the extract → match → score chain up to N times, each pass on the reports "
            "not scored yet. Stops early once nothing is missing (default: %(default)s)"
        ),
    )
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.debug:
        logging.getLogger("radmatch").setLevel(logging.DEBUG)
    if getattr(args, "fewshot", "") is None:
        logger.warning("No few-shot bundle: the prompts run zero-shot. Pass the bundle of the modality and anatomy.")
    try:
        args.func(args)
    except (ValueError, RuntimeError, OSError) as exc:
        logger.debug("Traceback:", exc_info=True)
        sys.exit(f"radmatch {args.command}: error: {exc}")


if __name__ == "__main__":
    main()
