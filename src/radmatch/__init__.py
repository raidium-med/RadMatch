"""RadMatch — LLM-based evaluation framework for radiology report generation.

`evaluate` scores predicted reports against their references by chaining the three stages.
The per-stage functions run them individually, each on the output of the previous one.
See README.md.
"""

from __future__ import annotations

from importlib.metadata import version as _version

from radmatch.finding_extraction.inference import extract_findings
from radmatch.indication_extraction.inference import extract_indications
from radmatch.matching.inference import match_dataset
from radmatch.pipeline import evaluate
from radmatch.scoring.score import score_dataset, summarize_dataset

__version__ = _version("radmatch")

__all__ = [
    "evaluate",
    "extract_findings",
    "extract_indications",
    "match_dataset",
    "score_dataset",
    "summarize_dataset",
]
