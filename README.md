# RadMatch: Auditable Radiology Report Evaluation via Finding-Level Matching

[![PyPI](https://img.shields.io/pypi/v/radmatch)](https://pypi.org/project/radmatch/)
[![CI](https://img.shields.io/github/actions/workflow/status/raidium-med/RadMatch/ci.yaml?branch=main&label=CI)](https://github.com/raidium-med/RadMatch/actions/workflows/ci.yaml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**RadMatch** is an LLM-based evaluation framework for radiology report generation. It extracts atomic findings from each report, matches predictions to ground truth on **clinical equivalence**, and characterizes every error across **ten clinical attribute dimensions** — so a discrepancy is reported as a laterality flip, a grade change or a missed measurement rather than an undifferentiated penalty. From these it reports the **count of errors on clinically relevant findings**, split into missed and unsupported findings, alongside **safety recall and precision**, at three significance tiers.

The headline score is **sER**, the clinically significant errors per report (`tiers.significant.errors_per_report`): the mean per-report count of errors involving non-routine findings, split as sER = sFN + sFP into reference findings missed or contradicted and claims the reference does not support. **Lower is better.** To compare with total error counts (significant and insignificant), use **aER** (`tiers.all`), the same count on findings of every significance.

**Every step is recorded:** the findings extracted from each report, which prediction matched which ground truth and why, and each attribute error with the judge's reasoning, written to disk by the commands and by the Python API when given an `output_dir`. So a score is **auditable**: it can always be traced back to the findings that produced it, and an optional [**dashboard**](#dashboard) reads those records back, taking you from a dataset-level number to the individual finding pair behind it.

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [Per-stage usage](#per-stage-usage)
- [How RadMatch works](#how-radmatch-works)
- [Dashboard](#dashboard)
- [Self-hosted models](#self-hosted-models)
- [Adding a new LLM provider](#adding-a-new-llm-provider)
- [Citation](#citation)
- [License](#license)

## Installation

Install the latest release from PyPI:

```bash
pip install radmatch                  # or: uv pip install radmatch
pip install "radmatch[dashboard]"     # with the optional results dashboard
```

Or install directly from source with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/raidium-med/RadMatch.git
cd RadMatch
uv sync
```

In a source checkout, prefix the commands below with `uv run`.

## Quick start

### 1. Serve the judge

The examples use [Gemma-4-31B](https://huggingface.co/google/gemma-4-31B-it) as extractor and judge, served locally with [vLLM](https://docs.vllm.ai) in fp8 (two 32 GB GPUs, or one GPU with 48 GB or more without `--tensor-parallel-size`):

```bash
vllm serve google/gemma-4-31B-it --port 8000 --tensor-parallel-size 2 \
  --quantization fp8 --kv-cache-dtype fp8 --max-model-len 65536 \
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}' \
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'

export RADMATCH_LOCAL_BASE_URL="http://localhost:8000/v1"
```

To use a hosted model instead, add its credentials to `.env` (`cp env.example .env`, then `source .env`) and pass its name, e.g. `--llm-judge gpt-5.5`. Out of the box RadMatch supports **OpenAI**, **Anthropic**, **Mistral**, and any OpenAI-compatible self-hosted endpoint. GPT and Claude models each work against either the vendor API or Azure — whichever the environment is configured for:

| Model family | Vendor API | Azure route |
|---|---|---|
| `gpt-*`, `kimi-*`, `deepseek-*` | `OPENAI_API_KEY` | `AZURE_OPENAI_ENDPOINT` + `AZURE_OPENAI_API_KEY` |
| `claude-*` | `ANTHROPIC_API_KEY` | `ANTHROPIC_FOUNDRY_BASE_URL` + `ANTHROPIC_FOUNDRY_API_KEY` |
| `magistral-*` | `MISTRAL_API_KEY` | — |

### 2. Run the pipeline

Extraction + matching + scoring in a single command:

```bash
radmatch evaluate \
  --reports-gt /path/to/ground_truth_reports \
  --reports-pred /path/to/predicted_reports \
  --output-dir /path/to/output \
  --workers 64 \
  --fewshot chest-ct
```

Reports are `<series>.txt` files, paired by filename across the two directories. Outputs are written under `/path/to/output/radmatch_results/`, with the headline numbers in `metrics_summary.json`. The judge is Gemma-4-31B unless `--llm-judge` names another model, and it also extracts the findings unless `--llm-extractor` does.

Re-running the same command computes only what is missing or whose inputs or config changed. An empty prediction misses every reference finding. A missing prediction, or a report that still fails after `--retry-passes` passes (default 3), is left out of the metrics and listed in `metadata.failed_reports`; one scored on a partial matching is listed in `metadata.degraded_reports`, and `--retry-degraded` matches it again.

### Python API

`radmatch.evaluate` is the function behind that command, on reports in memory:

```python
from radmatch import evaluate

results = evaluate(
    references=["Small left pleural effusion. No pneumothorax."],
    predictions=["No pleural effusion or pneumothorax."],
    fewshot="chest-xr",
    base_url="http://localhost:8000/v1",  # or RADMATCH_LOCAL_BASE_URL
)
results["tiers"]["significant"]["errors_per_report"]  # sER
results["per_report"][0]["tiers"]["significant"]["errors_total"]  # its per-report count
```

The inputs are lists aligned by position, or dictionaries keyed by report id. It returns the content of `metrics_summary.json` plus `per_report`, a list or dictionary like the inputs, with `None` for a report that failed or has no prediction. Its options and defaults are those of the command. Nothing is written unless `output_dir` is given, which writes the same files as the command and lets a rerun resume.

### Few-shot examples

Pass the `--fewshot <bundle>` of your modality and anatomy to every command except `extract_indications`. There is no default: the Python `evaluate` requires the argument (`fewshot=None` for zero-shot), the commands warn when it is left out, and an unknown bundle is an error. Bundles shipped: `abdomen-ct`, `abdomen-us`, `brain-mr`, `breast-mg`, `chest-ct`, `chest-xr`, `head-ct`, `msk-xr`. See [`src/radmatch/assets/fewshot/README.md`](https://github.com/raidium-med/RadMatch/blob/main/src/radmatch/assets/fewshot/README.md) to add your own.

## Per-stage usage

Each stage is also its own subcommand, so you can re-run just one: pass the same `--output-dir` to all of them, and use one output directory per set of reports, since `match` and `score` process every report found there. After a `match` with another config, `score` leaves out the matchings it has not redone. Findings and matches are cached on disk, so a costly earlier stage is reused across later-stage configurations.

### Stage 0: Extract study indications *(optional)*

When the study indication is available, parse it out of each report and pass it downstream as clinical context. It conditions finding significance, matching, and attribute-error judgements on the clinical question.

```bash
radmatch extract_indications \
  --reports /path/to/ground_truth_reports \
  --output-dir /path/to/indications \
  --workers 64
```

Writes one `<series>.txt` per report, empty where no indication was found. `evaluate --extract-indications` runs this step on the reference reports as part of the pipeline. Pass the directory with `--indications PATH` to `extract_findings`, `match` and `score` alike: a stage run without it uses no indication, and `score` rejects a matching made with another one. After `evaluate --extract-indications`, that directory is `<output-dir>/radmatch_results/indications`.

### Stage 1: Extract findings

```bash
radmatch extract_findings \
  --reports-gt /path/to/ground_truth_reports \
  --reports-pred /path/to/predicted_reports \
  --output-dir /path/to/output \
  --workers 64 \
  --fewshot chest-ct
```

- Use `--workers` to control concurrency.
- Use `--limit N` to try the setup on the first N reports; the full run then reuses them.
- Use `--findings-gt` to reuse existing ground-truth findings instead of re-extracting them.
- Use `--indications` to inject Stage 0 output as context.

Writes findings JSON into `radmatch_results/findings_gt/` and `radmatch_results/findings_pred/`.

### Stage 2: Match findings

```bash
radmatch match --output-dir /path/to/output --workers 64 --fewshot chest-ct
```

### Stage 3: Score the alignment

```bash
radmatch score --output-dir /path/to/output --workers 64 --fewshot chest-ct
```

## How RadMatch works

For each (ground-truth, predicted) report pair, RadMatch runs a three-stage pipeline:

```
Stage 0 (LLM x 1, optional) Extract the study indication from each report
Stage 1 (LLM x 2)           Extract atomic findings + clinical significance + side
Stage 2 (LLM x 1)           Many-to-many matching on clinical equivalence
Stage 3a (deterministic)    Comparators on structured attributes
Stage 3b (LLM x ⌈N/10⌉)     LLM judgement of free-text attributes (N = matched pairs)
Stage 3c (deterministic)    MUC classification + per-tier error counts
```

**Stage 1** breaks each report into atomic findings — single-sentence clinical observations — and tags each with its clinical significance (`critical` / `urgent` / `notable` / `routine`) and its side (`left` / `right` / `bilateral`, or none).

**Stage 2** matches every predicted finding to one or more ground-truth findings, and vice versa: an umbrella claim on one side ("Bilateral pleural effusions", "Multilevel cervical spondylosis C2-C3 through C7-T1") binds each atom it covers on the other. A negative denies only what it names: "No bowel obstruction" does not deny colitis, and a device in an organ does not contradict "organ normal". Status conflicts ("pneumothorax present" vs "no pneumothorax") and laterality flips (same organ and pathology, wrong side) still match, so Stage 3 records them as one error on the right dimension rather than as a miss plus an unsupported finding. Stage 2 sees only each finding's id, text, clinical status and side, in the few-shot examples and live alike, and only links findings; whether a link is correct is judged in Stage 3, so boilerplate such as "Study unremarkable" bound to a real abnormality comes out `INC`. Each report pair is matched in a single call; a long report needs a long answer, so that call gets three times `RADMATCH_REQUEST_TIMEOUT_S` (540 s by default), and a timeout is not retried.

**Stage 3** scores each matched pair on ten attribute dimensions: `clinical_status`, `location`, `laterality`, `extent`, `grade`, `appearance`, `diagnosis`, `certainty`, `comparison`, `measurement`. Status, side and comparison labels are compared by deterministic comparators, sizes and invented changes are flagged by the comparators and graded by the LLM, and the other six are graded by the LLM. Pairs whose outcome the rules already fix are not sent to the LLM: a status inversion, two normal statements (unless one hedges what is ruled out) and identical texts. Every detected error is `major` or `minor`. Each pair then lands in one of five MUC categories:

| Category | Meaning |
|---|---|
| `COR` | Matched, no attribute errors. |
| `PAR` | Matched with only minor errors — finding identified, descriptors imprecise. Counts as a hit in safety recalls. |
| `INC` | Matched but materially wrong: status inverted, or at least one major attribute error. Counts as a miss. |
| `MIS` | Ground-truth finding unmatched — missed by the model. |
| `SPU` | Predicted finding unmatched. An error only when it asserts an abnormality: the reference's silence is read as absence, so a normal statement it does not mention ("no pneumothorax") agrees with it and is not scored. |

### Error characterization

Every difference within a matched pair is attributed to one of ten dimensions and graded
`major` or `minor`, so an error profile says *what kind* of mistake a system makes.

| Dimension | Graded by | What it compares |
|---|---|---|
| `clinical_status` | comparator | Normal vs abnormal. Any disagreement is a status inversion, always major and the pair's only error (the size or side of a finding one report says is absent is not compared); Stage 1 gives the same observation the same status however it is phrased. |
| `laterality` | comparator | The side of the finding as Stage 1 extracts it: left, right, bilateral, or none (a midline or unpaired structure, a device, a side the report does not give). On two abnormal findings, a difference is major — a left/right flip, bilateral vs one side, a side the reference gives that the candidate leaves out — unless the two match groups cover the same side together ("bilateral hydronephrosis" vs a left and a right one). A side only the candidate gives is more detail, not an error, and no side against a bilateral reference is not an error either (a diffuse process is often called bilateral by inference only). Between two `routine` findings a side difference is minor. |
| `comparison` | comparator | Longitudinal trajectory. Major when it crosses between benign (`stable`, `improving`, `resolved`) and active (`worsening`, `new`). A new or growing change only one report gives (invented or left out by the candidate) is flagged, and the LLM grades it major on a finding followed by size (aneurysm, nodule, mass, lymph node, effusion, metastasis). |
| `measurement` | comparator + LLM | Counts, ratios and attenuation against per-category thresholds. Sizes: the comparator flags a difference (> 20 %, >= 2 mm) or a size the candidate leaves out, and the LLM grades it: major when it crosses a decision threshold of the structure (Fleischner and Lung-RADS 6 / 8 / 15 mm, node short axis 10 mm, aorta, spleen, bile and pancreatic ducts, ureteral stone, subdural hematoma, midline shift), differs by more than 20 % and at least 2 mm on a lesion followed by its size (nodule, mass, node, aneurysm, indeterminate lesion), or is left out on a lesion followed or staged by its size (mass, node, nodule at a follow-up threshold, aneurysm, indeterminate lesion, adnexal cyst over 3 cm) without a covering size class ("tiny", "subcentimeter", "< 5 mm"); minor when left out below every threshold, and on a benign lesion not followed by its size (simple cyst, fibroid, hemangioma, lipoma). A difference within measurement variability (at most 20 % or under 2 mm, on one side of every threshold) and a size only the candidate gives are not errors. |
| `location` | LLM | The location within the side: lobe, segment, level, station, organ part, vessel, device tip position. The side itself is `laterality`'s. Major for a focal lesion that needs follow-up or treatment placed in a different lobe, segment or organ part, and for a device tip in a different structure; a location the reference gives that the candidate leaves out (also when an umbrella statement does not place each finding it covers) is major when it guides staging, a procedure or a follow-up (a lymph node station, the segment of a mass, the level of a fracture), minor otherwise (a diffuse process, a benign finding, an expected post-surgical state); minor for a coarser or partly different distribution or predominance of a diffuse process (ground glass, atelectasis, emphysema, steatosis, diverticulosis). |
| `extent` | LLM | How far and how many: one lesion vs several, a focal vs a multifocal or diffuse lesion, invasion, vascular involvement, mass effect, complications. Major for one vs several lesions that need follow-up, confined vs invading, or mass effect or a complication only one report gives (also when the candidate adds it); how far a process spreads, left out by the candidate, is minor. |
| `grade` | LLM | Qualitative magnitude — mild / moderate / severe, small / large. Major two steps apart, for a structured category change (Bosniak, Lung-RADS), and for a high grade (severe, marked, large) or a structured category that calls for follow-up (Bosniak IIF, Lung-RADS 3) the candidate leaves out; one step, or a low or middle grade left out (mild, small, moderate), is minor. |
| `appearance` | LLM | What the finding looks like — shape, margin, composition, density, enhancement, calcification, gas. Major when the difference changes the differential (solid vs ground-glass, cystic vs solid) or when a feature of a complication, malignancy or urgency is left out (gas in a collection, necrosis, cavitation); different descriptors of one diffuse process, or a descriptive feature left out that signals none of these, are minor. |
| `diagnosis` | LLM | What the abnormality is — entity, subtype, age (acute vs chronic is major), cause of a secondary finding, device type. Major for two committed diagnoses that exclude each other (atelectasis vs pneumonia), a cause or subtype that changes management, an actionable reference diagnosis given only as an appearance ("opacity" vs pneumonia), or an actionable diagnosis the candidate adds without support; minor for a generic term on a diagnosis that is not actionable ("hypodense lesion" vs a simple cyst). Naming the diagnosis of what the reference describes is not an error. |
| `certainty` | LLM | Diagnostic hedging — definite vs probable vs possible, down to a hedged negative ("no definite") and an unhedged one. Two or more steps apart ("possible fracture" vs a definite fracture) is major, one step minor; a hedge on the cause only ("possibly secondary to") leaves the finding definite. |

`major` means the error would change management; `minor` means the prediction is partly right:
it leaves out a detail the reference gives that does not change management, or both give the detail and differ only slightly. Adding detail the reference does not give
is not an error. Two normal statements never differ by an error, however they are worded or whatever structures one
names and the other leaves out (except a hedge on what is ruled out), and nothing is major between two `routine` findings. Only `major` errors push a
matched pair to `INC`, plus any `certainty` error on a critical reference finding.

The dataset summary reports `attribute_breakdown` — a clean / minor / major count per
dimension — which localizes where a system errs, and `subsets` does the same per finding
type.

### Metrics

Every metric is computed on four significance tiers, each reported in its own `tiers.<tier>` block:

| Tier | Significance | Metrics |
|---|---|---|
| `all` | every significance | aER = aFN + aFP, aRec, aPrec: the count to compare with total error counts |
| `significant` | `critical` + `urgent` + `notable` | sER = sFN + sFP, sRec, sPrec: the count to compare with significant-error counts |
| `triage` | `critical` + `urgent` | tER = tFN + tFP, tRec, tPrec |
| `critical` | `critical` | cER = cFN + cFP, cRec, cPrec |

| Metric (key in `tiers.<tier>`) | Description |
|---|---|
| sER (`errors_per_report`) | Mean per-report count of `INC` + `MIS` + `SPU` asserting an abnormality, involving a finding of the tier. The headline number on the significant tier; lower is better. |
| sFN (`fn_per_report`) | Reference side: findings of the tier missed (`MIS`, `fn_mis_total`) or contradicted (`INC`, `fn_inc_total`). A routine normal statement the prediction does not repeat is not missed, as a normal statement the reference does not mention is not an sFP (a template difference); a pertinent negative is. In totals, `fn_total = gt_total − recall_hits`. |
| sFP (`fp_per_report`) | Prediction side: abnormalities of the tier with no reference counterpart (`SPU`, `fp_spu_total`), or contradicting a reference finding outside the tier, e.g. an abnormality where the reference says normal, or contradicting a reference finding that another predicted finding gets right (`INC`, `fp_inc_total`). |
| sRec (`recall`) | Fraction of the reference findings of the tier the model recalled, counting `COR` and `PAR` as hits. tRec is the safety floor: a model can look acceptable on average while missing most urgent findings, and a large gap from sRec means it is differentially worse on the highest-stakes findings. |
| sPrec (`precision`) | Of the predicted findings of the tier, the fraction crediting a real finding. Flags confident over-calling. `null` when the model predicted none. |
| errors per finding (`errors_per_finding`) | Errors over the findings at stake on the tier (`findings_total`): a rate that stays comparable between a rare subset and a common one. |

An `INC` counts once per reference finding, on the reference side when that finding is in the tier, so sER = sFN + sFP holds exactly. When another predicted finding gets that reference finding right, it is not missed, and the contradicting prediction counts once as an sFP instead. Two consequences: `fp_total` differs from `pred_total − precision_hits` by the `INC` pairs with both sides in the tier, which count as sFN, and the side depends on the tier, e.g. a `notable` finding contradicted by an `urgent` claim is an sFN but a tFP.

Findings are also reported in `subsets` — `measurement`, `comparison`, `abnormal-regular`, `normal-regular` — each with its own MUC counts and `tiers` block.

### Significance tiers

Adapted from the ACR Actionable Findings Framework and the RSNA communication colour codes. Everything above `routine` counts as significant.

| Tier | ACR | Examples |
|---|---|---|
| `critical` | red | Pneumothorax (present *or* ruled out in trauma), aortic dissection, massive PE, acute stroke, ICH |
| `urgent` | orange | Pulmonary edema, new suspicious mass, subsegmental PE, large or loculated effusion, abscess |
| `notable` | yellow | Needs follow-up, workup or treatment: an indeterminate lesion (a CT lung nodule of 6 mm or more, a liver or kidney lesion of 1 cm or more or enhancing), organ enlargement, hollow-organ wall thickening, lobar atelectasis, a pleural effusion more than trace, moderate or severe coronary artery calcification, lines and tubes whose position is checked, an organ (or part of one) surgically removed or transplanted |
| `routine` | green | "Liver unremarkable", "no effusion" in general screening; findings that need no follow-up: anatomic variants, benign or small lesions (probable liver and kidney cysts, a CT lung nodule under 6 mm, a gallbladder polyp under 6 mm, a thyroid nodule under 15 mm on CT, calcified granulomas, small non-obstructing kidney stones, steatosis), minimal or residual findings (subsegmental atelectasis, mild bronchial wall thickening, trace fluid), age-related and degenerative change (atherosclerosis, mild coronary artery calcification, an aorta below the dilatation threshold), expected post-treatment states (postoperative changes that remove no organ, devices in place) |

A finding the report gives as a sign or complication of an acute finding (perirenal stranding with an obstructing stone) takes that finding's tier, and a finding the indication asks about (a nodule work-up, an oncologic follow-up) is not lowered by the size limits.

### Output files

```
<output-dir>/radmatch_results/
├── metrics_summary.json             # dataset-level aggregate — the headline file
├── findings_gt/<series>.json        # Stage 1 — atomic findings from each GT report
├── findings_pred/<series>.json      # Stage 1 — atomic findings from each prediction
├── findings_{gt,pred}_config.json   # Stage 1 — the extraction config the findings came from
├── findings_{gt,pred}_inputs.json   # Stage 1 — hash of the text and indication of each report
├── matching_config.json             # Stage 2 — the config of the last `match`
├── matching/<series>.json           # Stage 2 — finding-pair alignment + reasoning
├── attribute_errors/<series>.json   # Stage 3 — raw errors + MUC records per matched pair
├── per_report_metrics/<series>.json # per-report `tiers` block (totals) and MUC counts
└── indications/<series>.txt         # the indication used as context, when supplied
```

### Output formats

<details>
<summary>Finding JSON (Stage 1 output)</summary>

```json
[
  {
    "finding_id": "s1_001",
    "text": "Single-sentence clinical observation.",
    "clinical_status": "normal|abnormal",
    "clinical_significance": "critical|urgent|notable|routine",
    "laterality": "left|right|bilateral | null",
    "comparison": "stable|improving|worsening|new|resolved | null",
    "measurements": [
      { "value": 5.2, "unit": "mm", "category": "size|count|attenuation|ratio|other" }
    ]
  }
]
```

</details>

<details>
<summary>Matching JSON (Stage 2 output)</summary>

```json
{
  "matches": [
    {
      "pred_id": "s1_003",
      "gt_id": "s1_001",
      "reasoning": "Brief explanation of the match"
    }
  ],
  "unmatched_pred": ["pred_002"],
  "unmatched_gt": ["gt_003"]
}
```

</details>

<details>
<summary><code>metrics_summary.json</code> (aggregated metrics)</summary>

```json
{
  "metadata": {
    "radmatch_version": "0.4.1",
    "llm_judge": "local:google/gemma-4-31B-it",
    "fewshot": "chest-ct",
    "n_reports": 100,
    "n_failed_reports": 0,
    "failed_reports": [],
    "degraded_reports": [],
    "total_gt_findings": 401,
    "total_pred_findings": 382,
    "runtime": 612.9,
    "token_usage": { "prompt_tokens": 4565000, "completion_tokens": 211000, "calls": 396 },
    "token_cost": 0.0
  },
  "tiers": {
    "significant": {
      "significance": ["critical", "urgent", "notable"],
      "errors_per_report": 1.31,
      "fn_per_report": 0.98,
      "fp_per_report": 0.33,
      "errors_total": 131,
      "fn_total": 98,
      "fp_total": 33,
      "fn_mis_total": 35,
      "fn_inc_total": 63,
      "fp_spu_total": 18,
      "fp_inc_total": 15,
      "findings_total": 313,
      "errors_per_finding": 0.42,
      "recall": 0.65,
      "recall_hits": 182,
      "gt_total": 280,
      "precision": 0.83,
      "precision_hits": 190,
      "pred_total": 230
    },
    "triage": { "significance": ["critical", "urgent"], "errors_per_report": 0.52, "...": "..." },
    "critical": { "significance": ["critical"], "errors_per_report": 0.17, "...": "..." }
  },
  "muc_counts": { "COR": 215, "PAR": 72, "INC": 80, "MIS": 41, "SPU": 22 },
  "attribute_breakdown": {
    "location": { "evaluated": 287, "clean": 240, "minor": 31, "major": 16 },
    "grade": { "...": "..." }
  },
  "subsets": { "measurement": { "muc_counts": { "...": "..." }, "tiers": { "...": "..." } } }
}
```

Each tier block carries the counts behind every rate (`fn_total = gt_total - recall_hits`),
per-report files and subsets carry the same block with totals only, and `attribute_breakdown`
has one entry per dimension.

</details>

## Dashboard

The optional **RadMatch Evaluation Dashboard** explores results report by report — findings side by side, coloured by match outcome, with the attribute errors and judge reasoning behind each pair.

A selector above the metric cards switches between the all, significant (default), triage and critical tiers: errors per report split into false negatives and false positives, recall and precision.

```bash
pip install "radmatch[dashboard]"

# one-time index per results dir, for fast filtering
python -m radmatch.dashboard.build_dashboard_data --results-dir /path/to/output

radmatch-dashboard
```

Then point it at `/path/to/output` in the sidebar, or open `http://localhost:8501/?results_dir=/path/to/output` directly.

## Self-hosted models

Any open model behind an **OpenAI-compatible** endpoint (vLLM, SGLang, Ollama, TGI, ...) works, which keeps report text off a hosted API. Address it with a `local:` prefix, where the part after the prefix matches the server's served-model name, and point `RADMATCH_LOCAL_BASE_URL` at the server (`RADMATCH_LOCAL_API_KEY` if it needs one). The [Quick start](#quick-start) serves Gemma-4-31B this way; on a single smaller GPU, `google/gemma-4-12B-it` fits one card.

- `--llm-extractor` and `--llm-judge` are independent, so you can mix a local extractor with a hosted judge.
- Structured output uses the OpenAI `response_format` json_schema, which recent vLLM/SGLang map to guided decoding — use a server version that supports it.
- Set `--workers` to the server's concurrency; continuous batching does the rest.
- Local requests are sent with `temperature=0` and `seed=42` so repeat runs are reproducible; hosted APIs expose no equivalent guarantee. Override with `RADMATCH_LOCAL_TEMPERATURE` / `RADMATCH_LOCAL_SEED`. Continuous batching can still perturb greedy decoding, so determinism is close but not guaranteed.

## Adding a new LLM provider

RadMatch ships with clients for **OpenAI**, **Anthropic**, **Mistral**, and a generic OpenAI-compatible local client. Adding another hosted provider is three mechanical steps:

1. **Register the model(s)** in `src/radmatch/constants.py` by adding a new key to `MODEL_CATALOG`:

   ```python
   MODEL_CATALOG: dict[str, dict[str, dict[str, float] | None]] = {
       "mistral": {"magistral-medium-2509": {"input": 2.00, "output": 5.00, "cached_input": 0.20}},
       "openai": {"gpt-5.5": {...}, ...},
       "my_provider": {"my-model-v1": None},   # <-- add your provider and model IDs
   }
   ```

   Prices are USD per 1M tokens and only feed `token_cost`; `None` registers the model without pricing it.

2. **Implement a client** in `src/radmatch/llm_utils/llm_clients.py` — subclass `Client` and implement `complete(messages, response_format, max_tokens, timeout)`. `OpenAIClient` and `MistralClient` are working references.

3. **Wire the factory** in the same file: add a branch to `build_client`, and the required environment variables to `_PROVIDER_ENV_VARS`, so that it raises when they are missing. Each entry there is a tuple of alternative variable sets, so a provider reachable two ways is satisfied by either.

Document the new variables in `env.example`.

## Citation

If you use RadMatch, please cite:

```bibtex
@article{corbiere2026radmatch,
  title   = {RadMatch: Auditable Radiology Report Evaluation via Finding-Level Matching},
  author  = {Corbi{\`e}re, Charles and Machado, L{\'e}o and Callard, Baptiste and Charley, Aubin and
             Le Floch, Korentin and Willemink, Martin and Manceron, Pierre and Dancette, Corentin},
  journal = {arXiv preprint arXiv:2609.01470},
  year    = {2026},
}
```

## License

RadMatch is released under the [Apache License 2.0](https://github.com/raidium-med/RadMatch/blob/main/LICENSE).
