"""LLM-based indication extractor.

One LLM call per report → `{"indication": str}`. Empty string when the
report has no indication block. With `output_dir`, each result is written to
`<output_dir>/<series_uuid>.txt`, which `io.load_texts` reads back.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Mapping

from radmatch import constants, io
from radmatch.llm_utils import llm_clients, prompts

logger = logging.getLogger(__name__)


_INDICATION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "indication_output",
        "schema": {
            "type": "object",
            "properties": {
                "indication": {"type": "string"},
            },
            "required": ["indication"],
            "additionalProperties": False,
        },
    },
}


def _extract_one(report_text: str | None, client: llm_clients.Client, system_prompt: str) -> str:
    if not report_text:
        return ""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": report_text},
    ]
    parsed = json.loads(llm_clients.call_llm(client, messages, response_format=_INDICATION_SCHEMA))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("indication"), str):
        raise ValueError('LLM response missing "indication" string')
    return parsed["indication"].strip()


def extract_indications(
    reports: Mapping[str, str | None],
    llm_extractor: str,
    workers: int = 15,
    reasoning: str = "none",
    output_dir: Path | str | None = None,
    client_factory=llm_clients.build_client,
) -> dict[str, str]:
    """Extract the indication of each `{series_uuid: text}` report, returned the same way
    (empty when the report has none, absent when the extraction failed).

    With `output_dir`, each result is written to `<series_uuid>.txt` and reused by the next run
    as long as the report and the config are the same; the failures go to `failed_reports.json`.
    """
    system_prompt = prompts.load_prompt(prompts.PROMPT_INDICATION_EXTRACTION)
    indications: dict[str, str] = {}
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        inputs = {s: io.fingerprint([llm_extractor, reasoning, system_prompt, text]) for s, text in reports.items()}
        io.discard_changed_inputs(inputs, output_dir, ".txt", adopt_unrecorded=False)
        indications = {
            s: io.read_text_file(output_dir / f"{s}.txt") or "" for s in reports if (output_dir / f"{s}.txt").exists()
        }
    to_process = [s for s in reports if s not in indications]

    io.log_stage_banner(
        "INDICATION EXTRACTION",
        [
            ("model", llm_extractor),
            ("output", output_dir),
            ("workers", workers),
            ("reasoning", reasoning),
        ],
    )
    logger.info("Reports found:     %6d", len(reports))
    logger.info("  • to process:    %6d", len(to_process))
    logger.info("  • cached:        %6d", len(indications))

    client = client_factory(model=llm_extractor, reasoning=reasoning) if to_process else None

    def _extract(series_uuid: str) -> str:
        indication = _extract_one(reports[series_uuid], client, system_prompt)
        if output_dir:
            io.save_texts({series_uuid: indication}, output_dir)
        return indication

    extracted, failures = io.run_per_report(to_process, _extract, workers, "Indication extraction")
    indications |= extracted
    if output_dir:
        io.save_failures(failures, output_dir / constants.FAILED_REPORTS_FILE)

    nonempty = sum(1 for v in indications.values() if v)
    io.log_stage_summary(
        "INDICATION SUMMARY",
        [
            f"  Reports processed:   {len(to_process):6d}",
            f"  Reports failed:      {len(failures):6d}",
            f"  Non-empty results:   {nonempty:6d}",
            f"  Empty results:       {len(indications) - nonempty:6d}",
        ],
    )
    return indications
