"""Stage 2 — align the predicted findings with the reference ones, one LLM call per report pair.

`match_dataset` is the entry point; `utils` holds the JSON schema, the validation and the prompt assembly.
"""

from radmatch.matching.inference import match_dataset

__all__ = ["match_dataset"]
