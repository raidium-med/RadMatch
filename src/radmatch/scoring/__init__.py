"""Stage 3 — score the alignment produced by Stage 2.

Three sub-stages: `comparators` (3a, deterministic), `text_errors` (3b, one LLM call per
chunk of up to 10 matched pairs for the free-text dimensions), `metrics` (3c, MUC
classification and aggregation). `score_dataset` and `summarize_dataset` are the entry points.
"""

from radmatch.scoring.score import score_dataset, summarize_dataset

__all__ = ["score_dataset", "summarize_dataset"]
