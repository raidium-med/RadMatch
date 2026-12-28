"""I/O + orchestration helpers shared across stages.

Holds:
- JSON / text file utilities (read, write, validate-and-load).
- Loaders that read a directory of reports or stage outputs into `{series_uuid: content}`.
- `run_per_report`, the thread pool of every stage, in which a report can fail alone.
- Consistent stage-banner / stage-summary logging helpers.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Callable, Mapping, Sequence, TypeVar

from tqdm import tqdm

logger = logging.getLogger(__name__)

T = TypeVar("T")
R = TypeVar("R")


def read_text_file(file_path: Path) -> str | None:
    """Read stripped text from a file: empty string for an empty file, None for an unreadable one."""
    try:
        return file_path.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, OSError) as exc:
        logger.error("Failed to read %s: %s", file_path.name, exc)
        return None


def fingerprint(obj: object) -> str:
    """Short, stable content hash of a JSON-serializable object, for cache stamps."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def load_json(path: Path, default: T | None = None, raise_on_error: bool = True) -> object | T:
    """Read JSON from disk with helpful error messages."""
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if raise_on_error:
            raise
        logger.warning("JSON file not found: %s", path)
        return default

    content = content.strip()
    if not content:
        if raise_on_error:
            raise ValueError(f"Empty JSON file: {path}")
        logger.warning("Empty JSON file: %s", path)
        return default

    try:
        return json.loads(content)
    except json.JSONDecodeError as exc:
        if raise_on_error:
            raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
        logger.error("Invalid JSON in %s: %s", path, exc)
        return default


def save_json(data: object, path: Path, indent: int = 2, ensure_ascii: bool = False) -> None:
    """Save data as JSON, written atomically.

    Temp file + `os.replace`, so an interrupted run can't leave a half-written cache
    file — the Stage 1 cache is existence-based and would treat it as complete.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=indent, ensure_ascii=ensure_ascii)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(payload)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def load_texts(directory: Path) -> dict[str, str | None]:
    """Read every `<series_uuid>.txt` of a directory, stripped; None for an unreadable file."""
    paths = sorted(directory.glob("*.txt"))
    if not paths:
        raise ValueError(f"No .txt files found in {directory}")
    return {path.stem: read_text_file(path) for path in paths}


def save_texts(texts: Mapping[str, str | None], directory: Path) -> None:
    """Write each text to `<series_uuid>.txt`, leaving out the unreadable ones."""
    directory.mkdir(parents=True, exist_ok=True)
    for series_uuid, text in texts.items():
        if text is not None:
            (directory / f"{series_uuid}.txt").write_text(text, encoding="utf-8")


def add_missing_predictions(
    predictions: Mapping[str, str | None], references: Mapping[str, object]
) -> dict[str, str | None]:
    """`predictions`, plus None for every reference without one, so that it is listed as failed."""
    missing = [s for s in references if s not in predictions]
    if missing:
        logger.warning("%d reference(s) have no prediction and are listed as failed.", len(missing))
    return {**predictions, **dict.fromkeys(missing)}


def load_json_dir(directory: Path) -> dict[str, object]:
    """Read every `<series_uuid>.json` of a directory, without the unreadable ones."""
    contents = {path.stem: load_json(path, raise_on_error=False) for path in sorted(directory.glob("*.json"))}
    return {series_uuid: content for series_uuid, content in contents.items() if content is not None}


def discard_changed_inputs(inputs: Mapping[str, str], directory: Path, suffix: str, adopt_unrecorded: bool) -> None:
    """Drop the `<series_uuid><suffix>` outputs of a stage whose input fingerprint is not the one recorded
    in `<directory>_inputs.json`, then record `inputs`. An output without a recorded input is kept only
    with `adopt_unrecorded`, and a warning."""
    inputs_path = directory.parent / f"{directory.name}_inputs.json"
    recorded = load_json(inputs_path) if inputs_path.exists() else {}
    changed = [
        path
        for s, digest in inputs.items()
        if recorded.get(s, digest if adopt_unrecorded else None) != digest
        and (path := directory / f"{s}{suffix}").exists()
    ]
    for path in changed:
        path.unlink()
    if changed:
        logger.info("%d report(s) in %s have new inputs; re-extracting", len(changed), directory.name)
    unrecorded = sum(1 for s in inputs if s not in recorded and (directory / f"{s}{suffix}").exists())
    if unrecorded:
        logger.warning(
            "%d report(s) in %s were extracted by a version that did not record its inputs and are reused as they are. "
            "If these reports changed since, delete their files there.",
            unrecorded,
            directory.name,
        )
    save_json({**recorded, **inputs}, inputs_path)


def save_failures(failures: Sequence[dict], path: Path) -> None:
    """Record the reports a stage failed on, replacing those of its previous run."""
    if failures:
        save_json(failures, path)
        logger.info("Saved %d failed reports to: %s", len(failures), path)
    else:
        path.unlink(missing_ok=True)


# ============================================================================
# Stage logging helpers
# ============================================================================


_BANNER_WIDTH = 90


def log_stage_banner(title: str, config: Sequence[tuple[str, object]]) -> None:
    """Top-of-stage banner with config bullets. Used by all three stage orchestrators."""
    logger.info("")
    logger.info("=" * _BANNER_WIDTH)
    logger.info(title)
    logger.info("-" * _BANNER_WIDTH)
    logger.info("Configuration:")
    label_width = max((len(label) for label, _ in config), default=0)
    for label, value in config:
        logger.info("  • %-*s %s", label_width + 1, f"{label}:", value if value is not None else "None")
    logger.info("=" * _BANNER_WIDTH)
    logger.info("")


def log_stage_summary(title: str, lines: Sequence[str]) -> None:
    """Bottom-of-stage summary block."""
    logger.info("")
    logger.info("-" * _BANNER_WIDTH)
    logger.info(title)
    for line in lines:
        logger.info(line)
    logger.info("=" * _BANNER_WIDTH)


# ============================================================================
# Parallel processing
# ============================================================================


def run_per_report(
    series_uuids: Sequence[str], work_fn: Callable[[str], R], workers: int, desc: str
) -> tuple[dict[str, R], list[dict]]:
    """Run `work_fn` on every report in a thread pool; return `{series_uuid: result}` and the
    failures as `{"series_uuid", "reason"}`. A report whose `work_fn` raises is logged, not fatal."""
    results: dict[str, R] = {}
    failures: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(work_fn, s): s for s in series_uuids}
        for future in tqdm(
            concurrent.futures.as_completed(futures), total=len(futures), desc=desc, unit="report", disable=not futures
        ):
            series_uuid = futures[future]
            try:
                results[series_uuid] = future.result()
            except Exception as exc:  # noqa: BLE001 — LLM clients can raise anything provider-specific
                logger.error("[Report %s] %s failed: %s", series_uuid, desc, exc)
                logger.debug("Traceback:", exc_info=True)
                failures.append({"series_uuid": series_uuid, "reason": str(exc)})
    return results, failures
