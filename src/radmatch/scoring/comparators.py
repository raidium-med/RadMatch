"""Stage 3a — deterministic comparators over the structured fields of a matched pair.

`clinical_status` (inversion → INC downstream), `laterality` (a side difference the
match groups do not resolve → major), `comparison` (cross-bucket → major) and
`measurement` (ratio, count and attenuation thresholds; sizes are flagged minor for the
Stage 3b judge). No LLM call; the free-text dimensions are Stage 3b's job
(`scoring.text_errors`).
"""

from __future__ import annotations

from itertools import permutations
from math import perm
from typing import Callable, Iterable, Sequence

from radmatch import constants

# Modality-agnostic. Anatomy-specific cliffs (spleen 130 mm, AAA 55 mm, Fleischner
# bands) need covariates the measurement lacks, so they are left to the LLM path.
_SIZE_REL_DIFF_FLAG: float = 0.2  # rel-diff above which a `size` diff is flagged (the Stage 3b judge grades it)
_ATTENUATION_ABS_DIFF_MAJOR: float = 20.0  # abs HU diff above which `attenuation` diff is `major`
_RATIO_REL_DIFF_MAJOR: float = 0.3  # rel-diff above which `ratio` diff is `major`

# Floor (mm) on a relative-difference flag, at inter-observer reproducibility.
# Without it, 2 mm → 3 mm (+50%) would count as major.
_SIZE_ABS_FLOOR_MM: float = 2.0

# Tissue-characterization cliffs (HU): macroscopic fat (< -10), lipid-rich adrenal
# adenoma (<= 10), simple fluid (<= 20). Landing on opposite sides is major whatever
# the magnitude, catching sub-20-HU crossings the flat threshold misses.
# These are NON-CONTRAST cut-offs and the pipeline carries no acquisition phase, so
# they over-call on a contrast phase — the safe direction.
_ATTENUATION_CLIFFS_HU: tuple[float, ...] = (-10.0, 10.0, 20.0)


def _error(
    dimension: str,
    severity: str,
    pred_value: object | None,
    gt_value: object | None,
    reasoning: str,
    *,
    triggers_inc: bool = False,
) -> dict:
    err = {
        "dimension": dimension,
        "severity": severity,
        "pred_value": pred_value,
        "gt_value": gt_value,
        "reasoning": reasoning,
    }
    if triggers_inc:
        err["triggers_inc"] = True
    return err


# ============================================================================
# clinical_status
# ============================================================================


def classify_status_conflict(pred_status: str, gt_status: str) -> dict | None:
    """Status inversion is always `major` and triggers INC downstream."""
    if pred_status == gt_status:
        return None
    return _error(
        dimension="clinical_status",
        severity="major",
        pred_value=pred_status,
        gt_value=gt_status,
        reasoning=f"clinical_status differs: pred={pred_status!r} vs gt={gt_status!r}",
        triggers_inc=True,
    )


# ============================================================================
# laterality
# ============================================================================


def side_union(sides: Iterable[str | None]) -> str | None:
    """The side several findings cover together: left and right make bilateral."""
    given = {s for s in sides if s}
    if "bilateral" in given or {"left", "right"} <= given:
        return "bilateral"
    return next(iter(given), None)


def classify_laterality_conflict(
    pred_side: str | None,
    gt_side: str | None,
    pred_group_side: str | None,
    gt_group_side: str | None,
) -> dict | None:
    """A side difference is `major`: left vs right, bilateral vs one side, a gt side the pred leaves out. None when
    the two match groups cover the same side together ("bilateral hydronephrosis" vs a left and a right one), when
    only the pred gives a side (more detail), or when the pred gives none for a gt on both sides: a diffuse process
    is often called bilateral by inference only ("pulmonary vascular engorgement"), and either wording places it."""
    if pred_side == gt_side or gt_side is None or pred_group_side == gt_group_side:
        return None
    if pred_group_side is None and gt_group_side == "bilateral":
        return None
    return _error(
        dimension="laterality",
        severity="major",
        pred_value=pred_side,
        gt_value=gt_side,
        reasoning=f"side differs: pred={pred_side!r} vs gt={gt_side!r}",
    )


# ============================================================================
# comparison
# ============================================================================


def classify_comparison_conflict(
    pred_comparison: str | None,
    gt_comparison: str | None,
) -> dict | None:
    """Bucket-based comparison conflict severity.

    ACTIVE={worsening, new}, benign = the other values.
    Cross-bucket → major; same-bucket → minor; identical → no error;
    one-sided mention (one side None) → minor: an active change the pred
    invents or drops is graded major by the Stage 3b judge on a finding
    followed over time.
    """
    if pred_comparison == gt_comparison:
        return None
    if pred_comparison is None or gt_comparison is None:
        return _error(
            dimension="comparison",
            severity="minor",
            pred_value=pred_comparison,
            gt_value=gt_comparison,
            reasoning="one-sided comparison mention",
        )
    pred_active = pred_comparison in constants.ACTIVE_COMPARISONS
    gt_active = gt_comparison in constants.ACTIVE_COMPARISONS
    severity = "major" if pred_active != gt_active else "minor"
    reasoning = (
        f"comparison crosses activity bucket: pred={pred_comparison!r}, gt={gt_comparison!r}"
        if severity == "major"
        else f"comparison within same activity bucket: pred={pred_comparison!r}, gt={gt_comparison!r}"
    )
    return _error(
        dimension="comparison",
        severity=severity,
        pred_value=pred_comparison,
        gt_value=gt_comparison,
        reasoning=reasoning,
    )


# ============================================================================
# measurement
# ============================================================================


def _by_category(measurements: Sequence[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for m in measurements:
        cat = m.get("category", "other")
        out.setdefault(cat, []).append(m)
    return out


def _canonical_value(measurement: dict) -> float:
    """Value rescaled to the per-category base unit (mm for size, HU for attenuation, …).

    Falls back to the raw value when the unit is missing or unknown to
    `constants.MEASUREMENT_UNIT_CONVERSION`.
    """
    value = float(measurement.get("value", 0))
    unit = measurement.get("unit")
    if isinstance(unit, str):
        factor = constants.MEASUREMENT_UNIT_CONVERSION.get(unit.lower())
        if factor is not None:
            return value * factor
    return value


def _rel_diff_exceeds(pred: dict, gt: dict, threshold: float) -> bool:
    pv = _canonical_value(pred)
    gv = _canonical_value(gt)
    if gv == 0:
        return pv != 0
    return abs(pv - gv) / abs(gv) > threshold


def _crosses_cliff(pv: float, gv: float, boundaries: tuple[float, ...]) -> bool:
    """True when pred and GT fall on opposite sides of any diagnostic boundary.
    A value sitting exactly on a boundary is treated as the lower (normal) side."""
    return any((pv <= b) != (gv <= b) for b in boundaries)


def _align_categories(pred_measurements: Sequence[dict], gt_measurements: Sequence[dict]) -> list[dict]:
    """Pred measurements, each relabelled with the category of a gt measurement carrying the same value and unit:
    the two sides label categories independently, so a label disagreement on one quantity is not a difference."""
    out = []
    for m in pred_measurements:
        same = next(
            (g for g in gt_measurements if g.get("value") == m.get("value") and g.get("unit") == m.get("unit")), None
        )
        out.append({**m, "category": same.get("category", "other")} if same else m)
    return out


def classify_measurement_asymmetry(
    pred_measurements: Sequence[dict],
    gt_measurements: Sequence[dict],
    size_given_elsewhere: bool = False,
) -> list[dict]:
    """Per-category measurement comparison.

    A measurement only the pred gives is no error (added detail). A gt measurement the pred omits is a minor flag
    (none for a size another pred of the match group gives, `size_given_elsewhere`); the Stage 3b judge grades the
    omissions that matter. Same-category pairs go through `_MEASUREMENT_COMPARATORS`; a pred measurement with the
    value and unit of a gt one takes its category.
    """
    if not pred_measurements and not gt_measurements:
        return []
    pred_measurements = _align_categories(pred_measurements, gt_measurements)

    if not gt_measurements:
        return []

    if not pred_measurements:
        return [
            _error(
                "measurement",
                "minor",
                pred_value=None,
                gt_value=m,
                reasoning=f"pred omits a {m.get('category', 'other')} measurement gt records",
            )
            for m in gt_measurements
            if not (size_given_elsewhere and m.get("category") == "size")
        ]

    pred_by_cat = _by_category(pred_measurements)
    gt_by_cat = _by_category(gt_measurements)
    shared_cats = set(pred_by_cat) & set(gt_by_cat)

    errors: list[dict] = []

    for cat in set(gt_by_cat) - shared_cats:
        if size_given_elsewhere and cat == "size":
            continue
        for m in gt_by_cat[cat]:
            errors.append(
                _error(
                    "measurement",
                    "minor",
                    pred_value=None,
                    gt_value=m,
                    reasoning=f"pred omits a {cat} measurement gt records",
                )
            )

    # Pair by minimum total distance, not by list order: extraction may emit
    # "3.8 x 3.0 cm" one side and "3.0 x 3.8 cm" the other, where a naive `zip`
    # flags both axes as major. Brute force is fine — lists hold 1-3 items.
    for cat in shared_cats:
        pairs, extras_pred, extras_gt = _best_measurement_pairing(pred_by_cat[cat], gt_by_cat[cat])
        comparator = _MEASUREMENT_COMPARATORS.get(cat, _compare_other)
        for pm, gm in pairs:
            error = comparator(pm, gm, cat)
            if error is not None:
                errors.append(error)
        for gm in extras_gt:
            errors.append(
                _error(
                    "measurement",
                    "minor",
                    pred_value=None,
                    gt_value=gm,
                    reasoning=f"pred omits an extra {cat} measurement gt records",
                )
            )

    return errors


def _sorted_alignment(small_vals: list[float], large_vals: list[float]) -> tuple[int, ...]:
    """Index in `large_vals` of each small value, at the minimum total |difference|.

    On a line some optimal alignment keeps both sorted orders, so a dynamic
    program over the two sorted lists finds it in O(n·m).
    """
    si = sorted(range(len(small_vals)), key=small_vals.__getitem__)
    li = sorted(range(len(large_vals)), key=large_vals.__getitem__)
    n, m = len(si), len(li)
    # cost[a][b]: the a smallest small values aligned within the b smallest large values
    cost = [[0.0] * (m + 1)] + [[float("inf")] * (m + 1) for _ in range(n)]
    for a in range(1, n + 1):
        for b in range(a, m + 1):
            pair = cost[a - 1][b - 1] + abs(small_vals[si[a - 1]] - large_vals[li[b - 1]])
            cost[a][b] = min(cost[a][b - 1], pair)
    out = [0] * n
    a, b = n, m
    while a:
        if b > a and cost[a][b] == cost[a][b - 1]:
            b -= 1
        else:
            out[si[a - 1]] = li[b - 1]
            a, b = a - 1, b - 1
    return tuple(out)


def _best_measurement_pairing(
    pred_ms: Sequence[dict],
    gt_ms: Sequence[dict],
) -> tuple[list[tuple[dict, dict]], list[dict], list[dict]]:
    """Optimal min-distance assignment between two same-category measurement lists.

    Brute-forces all ways to align `min(len(pred), len(gt))` items between the
    two lists, picking the alignment that minimizes total canonical-value
    distance. The unmatched items on the longer side become "extras". For the
    typical n ≤ 5 measurements per category in radiology this is microseconds;
    past 8! alignments (a list of ten nodes with two dimensions each) the same
    minimum comes from `_sorted_alignment`.
    """
    pred_list = list(pred_ms)
    gt_list = list(gt_ms)
    if not pred_list or not gt_list:
        return [], pred_list, gt_list

    if len(pred_list) <= len(gt_list):
        smaller, larger = pred_list, gt_list
        small_is_pred = True
    else:
        smaller, larger = gt_list, pred_list
        small_is_pred = False

    n_small = len(smaller)
    small_vals = [_canonical_value(m) for m in smaller]
    large_vals = [_canonical_value(m) for m in larger]
    best_cost = float("inf")
    # `best_indices` is guaranteed set by the loop: the empty-input guard above
    # ensures n_small ≥ 1, so permutations() yields at least one tuple, and any
    # finite cost beats the float('inf') sentinel on the first iteration.
    best_indices: tuple[int, ...] = ()
    if perm(len(larger), n_small) > 40320:
        best_indices = _sorted_alignment(small_vals, large_vals)
    else:
        for indices in permutations(range(len(larger)), n_small):
            cost = sum(abs(small_vals[i] - large_vals[indices[i]]) for i in range(n_small))
            if cost < best_cost:
                best_cost = cost
                best_indices = indices

    used = set(best_indices)
    extras_large = [larger[j] for j in range(len(larger)) if j not in used]
    if small_is_pred:
        pairs = [(smaller[i], larger[best_indices[i]]) for i in range(n_small)]
        return pairs, [], extras_large
    pairs = [(larger[best_indices[i]], smaller[i]) for i in range(n_small)]
    return pairs, extras_large, []


# ============================================================================
# Per-category measurement comparators (dispatched from classify_measurement_asymmetry)
# ============================================================================


def _size_unit_kind(measurement: dict) -> str | None:
    """`length` / `volume` for a known unit, the unit itself for an unknown one, None when there is no unit."""
    unit = measurement.get("unit")
    if not isinstance(unit, str) or not unit:
        return None
    return constants.MEASUREMENT_SIZE_UNIT_KIND.get(unit.lower(), unit.lower())


def _compare_size(pm: dict, gm: dict, _cat: str) -> dict | None:
    pk, gk = _size_unit_kind(pm), _size_unit_kind(gm)
    if pk and gk and pk != gk:
        return _error(
            "measurement", "minor", pred_value=pm, gt_value=gm, reasoning="sizes given in units that cannot be compared"
        )
    if _rel_diff_exceeds(pm, gm, _SIZE_REL_DIFF_FLAG) and (
        abs(_canonical_value(pm) - _canonical_value(gm)) >= _SIZE_ABS_FLOOR_MM
    ):
        return _error(
            "measurement", "minor", pred_value=pm, gt_value=gm, reasoning="size relative difference > 20% (≥2mm)"
        )
    return None


def _compare_ratio(pm: dict, gm: dict, _cat: str) -> dict | None:
    if _rel_diff_exceeds(pm, gm, _RATIO_REL_DIFF_MAJOR):
        return _error("measurement", "major", pred_value=pm, gt_value=gm, reasoning="ratio relative difference > 30%")
    return None


def _compare_count(pm: dict, gm: dict, _cat: str) -> dict | None:
    if pm.get("value") != gm.get("value"):
        return _error("measurement", "major", pred_value=pm, gt_value=gm, reasoning="count value differs")
    return None


def _compare_attenuation(pm: dict, gm: dict, _cat: str) -> dict | None:
    pv = _canonical_value(pm)
    gv = _canonical_value(gm)
    if _crosses_cliff(pv, gv, _ATTENUATION_CLIFFS_HU):
        return _error(
            "measurement",
            "major",
            pred_value=pm,
            gt_value=gm,
            reasoning="attenuation crosses a tissue-characterization boundary (HU)",
        )
    if abs(pv - gv) > _ATTENUATION_ABS_DIFF_MAJOR:
        return _error("measurement", "major", pred_value=pm, gt_value=gm, reasoning="attenuation abs-diff > 20 HU")
    return None


def _compare_other(pm: dict, gm: dict, cat: str) -> dict | None:
    if pm.get("value") != gm.get("value"):
        return _error("measurement", "minor", pred_value=pm, gt_value=gm, reasoning=f"{cat} measurement value differs")
    return None


_MEASUREMENT_COMPARATORS: dict[str, Callable[[dict, dict, str], "dict | None"]] = {
    "size": _compare_size,
    "ratio": _compare_ratio,
    "count": _compare_count,
    "attenuation": _compare_attenuation,
}


# ============================================================================
# Stage 3a entry point
# ============================================================================


def compute_structured_errors(
    pred: dict,
    gt: dict,
    size_given_elsewhere: bool = False,
    group_sides: tuple[str | None, str | None] | None = None,
) -> list[dict]:
    """Aggregate Stage 3a errors across status, laterality, comparison, measurement. `size_given_elsewhere`: another
    pred matched to the same gt gives a size, so this pred omitting one is not an omission of the group.
    `group_sides`: the sides the abnormal findings of the pair's pred and gt match groups cover together."""
    errors: list[dict] = []
    status_err = classify_status_conflict(pred.get("clinical_status", ""), gt.get("clinical_status", ""))
    if status_err is not None:
        return [status_err]  # the inversion is the error; sizes or changes of an absent finding are not compared
    if pred.get("clinical_status") == gt.get("clinical_status") == "normal":
        return []  # two normal statements differ only by template
    if pred.get("clinical_status") == gt.get("clinical_status") == "abnormal":
        pred_side, gt_side = pred.get("laterality"), gt.get("laterality")
        laterality_err = classify_laterality_conflict(pred_side, gt_side, *(group_sides or (pred_side, gt_side)))
        if laterality_err is not None:
            if gt.get("clinical_significance") == pred.get("clinical_significance") == "routine":
                laterality_err["severity"] = "minor"  # the side of findings nobody follows up changes nothing
            errors.append(laterality_err)
    comparison_err = classify_comparison_conflict(pred.get("comparison"), gt.get("comparison"))
    if comparison_err is not None:
        errors.append(comparison_err)
    errors.extend(
        classify_measurement_asymmetry(
            pred.get("measurements", []), gt.get("measurements", []), size_given_elsewhere=size_given_elsewhere
        )
    )
    return errors
