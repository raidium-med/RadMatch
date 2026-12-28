"""Stage 2 — batched matching: validation, retry, fallback, canonical order."""

from __future__ import annotations

import pytest

from radmatch.matching import inference, utils

# ============================================================================
# match_findings — happy path + retry + fallback
# ============================================================================


def _matches_ok(*pairs) -> dict:
    return {
        "matches": [{"pred_id": p, "gt_id": g, "reasoning": ""} for p, g in pairs],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }


def test_direct_match_three_pairs(fake_client, ok, make_finding):
    gt = [make_finding("gt_1"), make_finding("gt_2"), make_finding("gt_3")]
    pred = [make_finding("p_1"), make_finding("p_2"), make_finding("p_3")]
    client = fake_client(ok(_matches_ok(("p_1", "gt_1"), ("p_2", "gt_2"), ("p_3", "gt_3"))))
    out = inference.match_findings(pred, gt, "s1", client)
    assert len(out["matches"]) == 3
    assert out["validation_fallback"] is False
    assert out["retries"] == 0


def test_all_unmatched_in_each_direction(fake_client, ok, make_finding):
    gt = [make_finding("gt_1")]
    pred = [make_finding("p_1")]
    client = fake_client(ok({"matches": [], "unmatched_pred": ["p_1"], "unmatched_gt": ["gt_1"]}))
    out = inference.match_findings(pred, gt, "s1", client)
    assert out["matches"] == []
    assert out["unmatched_pred"] == ["p_1"]
    assert out["unmatched_gt"] == ["gt_1"]


def test_validation_retry_then_success(fake_client, ok, make_finding):
    gt = [make_finding("gt_1"), make_finding("gt_2")]
    pred = [make_finding("p_1"), make_finding("p_2")]
    # `bad` omits gt_2 entirely (missing from both matches and unmatched) — still invalid under N:N.
    bad = ok(
        {
            "matches": [{"pred_id": "p_1", "gt_id": "gt_1", "reasoning": ""}],
            "unmatched_pred": ["p_2"],
            "unmatched_gt": [],
        }
    )
    good = ok(_matches_ok(("p_1", "gt_1"), ("p_2", "gt_2")))
    client = fake_client(bad, good)
    out = inference.match_findings(pred, gt, "s1", client)
    assert out["retries"] == 1
    assert out["validation_fallback"] is False
    assert len(client.calls) == 2


def test_validation_fallback_keeps_valid_matches(fake_client, ok, make_finding):
    """After max retries: keep individually-valid matches; orphans → unmatched."""
    gt = [make_finding("gt_1"), make_finding("gt_2")]
    pred = [make_finding("p_1"), make_finding("p_2")]
    # An unknown gt_id ("g_BOGUS") is the only invalid-under-N:N trigger that still
    # leaves one good match to salvage. p2's row is well-formed → fallback keeps it;
    # p1 (mapped to bogus gt) and g1 become orphans.
    bad = ok(
        {
            "matches": [
                {"pred_id": "p_1", "gt_id": "g_BOGUS", "reasoning": ""},
                {"pred_id": "p_2", "gt_id": "gt_2", "reasoning": ""},
            ],
            "unmatched_pred": [],
            "unmatched_gt": ["gt_1"],
        }
    )
    client = fake_client(bad, bad, bad)  # 1 initial + 2 retries

    out = inference.match_findings(pred, gt, "s1", client)
    assert out["validation_fallback"] is True
    # The p2→g2 match survives; the bogus row is dropped; p1 / g1 fall out as orphans.
    assert any(m["pred_id"] == "p_2" and m["gt_id"] == "gt_2" for m in out["matches"])
    assert "p_1" in out["unmatched_pred"]
    assert "gt_1" in out["unmatched_gt"]


def test_validation_allows_repeated_pred_id(fake_client, ok, make_finding):
    """1:N matching — one pred line covering several GT findings is valid output, no retry."""
    gt = [make_finding("gt_1"), make_finding("gt_2"), make_finding("gt_3")]
    pred = [make_finding("p_1")]  # umbrella pred ("Cerebellum unremarkable" etc.)
    client = fake_client(ok(_matches_ok(("p_1", "gt_1"), ("p_1", "gt_2"), ("p_1", "gt_3"))))
    out = inference.match_findings(pred, gt, "s1", client)
    assert out["validation_fallback"] is False
    assert out["retries"] == 0
    assert len(out["matches"]) == 3
    assert all(m["pred_id"] == "p_1" for m in out["matches"])
    assert out["unmatched_pred"] == []
    assert out["unmatched_gt"] == []


def test_validation_allows_repeated_gt_id(fake_client, ok, make_finding):
    """N:1 matching — several pred findings covering one umbrella GT is valid, no retry."""
    gt = [make_finding("gt_1")]  # umbrella GT ("Multiple bilateral renal cysts" etc.)
    pred = [make_finding("p_1"), make_finding("p_2"), make_finding("p_3")]
    client = fake_client(ok(_matches_ok(("p_1", "gt_1"), ("p_2", "gt_1"), ("p_3", "gt_1"))))
    out = inference.match_findings(pred, gt, "s1", client)
    assert out["validation_fallback"] is False
    assert out["retries"] == 0
    assert len(out["matches"]) == 3
    assert all(m["gt_id"] == "gt_1" for m in out["matches"])
    assert out["unmatched_pred"] == []
    assert out["unmatched_gt"] == []


@pytest.mark.parametrize(
    "reply",
    ["oops", "{}", "[]", "null", '{"matches": {}}', '{"matches": [{"pred_id": "p_1", "gt_id": "bogus"}]}'],
)
def test_no_usable_reply_raises(fake_client, make_finding, reply):
    """Nothing to fall back on: the report fails instead of scoring every finding as an error."""
    client = fake_client(reply, reply, reply)
    with pytest.raises(ValueError, match="no usable reply"):
        inference.match_findings([make_finding("p_1")], [make_finding("gt_1")], "s1", client)
    assert len(client.calls) == 3


def test_explicit_empty_matches_is_a_usable_reply(fake_client, make_finding):
    reply = '{"matches": [], "unmatched_pred": [], "unmatched_gt": []}'
    out = inference.match_findings([make_finding("p_1")], [make_finding("gt_1")], "s1", fake_client(*[reply] * 3))
    assert out["validation_fallback"] is True
    assert (out["matches"], out["unmatched_pred"], out["unmatched_gt"]) == ([], ["p_1"], ["gt_1"])


def test_fallback_keeps_the_last_usable_reply(fake_client, ok, make_finding):
    partial = ok({"matches": [{"pred_id": "p_1", "gt_id": "gt_1"}, {"pred_id": ["p_1"], "gt_id": "gt_1"}]})
    out = inference.match_findings(
        [make_finding("p_1")], [make_finding("gt_1")], "s1", fake_client(partial, "{}", "oops")
    )
    assert out["validation_fallback"] is True
    assert len(out["matches"]) == 1


def test_validation_fallback_survives_malformed_match_entries(fake_client, ok, make_finding):
    """If the LLM's final response has `matches: ["string-entry", 42, {...valid}]`,
    fallback salvage must skip the non-dict entries and keep the valid one — not
    crash on `.get()`."""
    gt = [make_finding("gt_1"), make_finding("gt_2")]
    pred = [make_finding("p_1"), make_finding("p_2")]
    # Two non-dict entries + one valid; validator rejects this shape so all
    # retries are exhausted and `_fallback_match_result` runs on this payload.
    bad = ok(
        {
            "matches": ["not-a-dict", 42, {"pred_id": "p_1", "gt_id": "gt_1", "reasoning": "ok"}],
            "unmatched_pred": [],
            "unmatched_gt": [],
        }
    )
    client = fake_client(bad, bad, bad)

    out = inference.match_findings(pred, gt, "s1", client)
    assert out["validation_fallback"] is True
    # The one valid pair survives; p2 / g2 fall out as unmatched.
    assert len(out["matches"]) == 1
    assert out["matches"][0]["pred_id"] == "p_1" and out["matches"][0]["gt_id"] == "gt_1"
    assert "p_2" in out["unmatched_pred"]
    assert "gt_2" in out["unmatched_gt"]


def test_status_conflict_still_matches(fake_client, ok, make_finding):
    """Stage 2 must still match status-conflicting pairs (INC is decided downstream)."""
    gt = [make_finding("gt_1", clinical_status="abnormal", text="Pneumothorax")]
    pred = [make_finding("p_1", clinical_status="normal", text="No pneumothorax")]
    client = fake_client(ok(_matches_ok(("p_1", "gt_1"))))
    out = inference.match_findings(pred, gt, "s1", client)
    assert len(out["matches"]) == 1


def test_canonical_order_independent_of_llm_order(fake_client, ok, make_finding):
    gt = [make_finding("gt_1"), make_finding("gt_2"), make_finding("gt_3")]
    pred = [make_finding("p_1"), make_finding("p_2"), make_finding("p_3")]
    # LLM returns out of order
    client = fake_client(ok(_matches_ok(("p_3", "gt_3"), ("p_1", "gt_1"), ("p_2", "gt_2"))))
    out = inference.match_findings(pred, gt, "s1", client)
    assert [m["pred_id"] for m in out["matches"]] == ["p_1", "p_2", "p_3"]


# ============================================================================
# Indication injection — Stage 2 user payload
# ============================================================================


def test_build_matching_messages_includes_indication():
    """`indication` should appear in the user-message JSON payload when set."""
    pred = [{"finding_id": "p_1", "text": "f"}]
    gt = [{"finding_id": "gt_1", "text": "f"}]
    msgs = utils.build_matching_messages(pred, gt, indication="Trauma — r/o pneumothorax")
    user_content = msgs[-1]["content"]
    assert '"indication": "Trauma — r/o pneumothorax"' in user_content


def test_build_matching_messages_omits_empty_indication():
    pred = [{"finding_id": "p_1", "text": "f"}]
    gt = [{"finding_id": "gt_1", "text": "f"}]
    msgs = utils.build_matching_messages(pred, gt, indication="")
    assert '"indication"' not in msgs[-1]["content"]


def test_match_findings_passes_indication_to_prompt(fake_client, ok, make_finding):
    """The indication string should travel from `match_findings` into the LLM messages."""
    gt = [make_finding("gt_1")]
    pred = [make_finding("p_1")]
    client = fake_client(ok(_matches_ok(("p_1", "gt_1"))))
    inference.match_findings(pred, gt, "s1", client, indication="Workup of hepatic mass")
    user_msg = client.calls[0]["messages"][-1]["content"]
    assert '"indication": "Workup of hepatic mass"' in user_msg


# ============================================================================
# validate_matching_output — id coverage rules
# ============================================================================


def test_validate_accepts_valid_output():
    parsed = {
        "matches": [{"pred_id": "p_1", "gt_id": "gt_1", "reasoning": ""}],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }
    assert utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"}) == []


def test_validate_accepts_repeated_pred_id_in_matches():
    """Same pred_id in multiple matches rows (1:N) — not an error."""
    parsed = {
        "matches": [
            {"pred_id": "p_1", "gt_id": "gt_1", "reasoning": ""},
            {"pred_id": "p_1", "gt_id": "gt_2", "reasoning": ""},
        ],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }
    assert utils.validate_matching_output(parsed, {"p_1"}, {"gt_1", "gt_2"}) == []


def test_validate_accepts_repeated_gt_id_in_matches():
    """Same gt_id in multiple matches rows (N:1 umbrella GT) — not an error."""
    parsed = {
        "matches": [
            {"pred_id": "p_1", "gt_id": "gt_1", "reasoning": ""},
            {"pred_id": "p_2", "gt_id": "gt_1", "reasoning": ""},
        ],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }
    assert utils.validate_matching_output(parsed, {"p_1", "p_2"}, {"gt_1"}) == []


def test_validate_rejects_duplicate_pred_gt_pair():
    """Exact (pred_id, gt_id) duplicates in `matches` are LLM noise — they
    would double-count downstream as two muc_records. Repeats on either
    side individually (1:N / N:1) are still valid; only exact pair repeats
    are rejected."""
    parsed = {
        "matches": [
            {"pred_id": "p_1", "gt_id": "gt_1", "reasoning": ""},
            {"pred_id": "p_1", "gt_id": "gt_1", "reasoning": "redundant"},
        ],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }
    errors = utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"})
    assert any("duplicate" in e and "p_1" in e and "gt_1" in e for e in errors)


def test_validate_flags_id_in_both_matched_and_unmatched():
    """A pred_id (or gt_id) can't be in both matches and unmatched."""
    parsed = {
        "matches": [{"pred_id": "p_1", "gt_id": "gt_1", "reasoning": ""}],
        "unmatched_pred": ["p_1"],
        "unmatched_gt": [],
    }
    errors = utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"})
    assert any("p_1" in e and "both" in e for e in errors)


def test_validate_flags_unknown_id():
    parsed = {
        "matches": [{"pred_id": "p_BOGUS", "gt_id": "gt_1", "reasoning": ""}],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }
    errors = utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"})
    assert any("p_BOGUS" in e for e in errors)


def test_validate_flags_missing_id():
    parsed = {
        "matches": [{"pred_id": "p_1", "gt_id": "gt_1", "reasoning": ""}],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }
    # p2 appears nowhere → orphan
    errors = utils.validate_matching_output(parsed, {"p_1", "p_2"}, {"gt_1"})
    assert any("p_2" in e for e in errors)


# ============================================================================
# validate_matching_output — shape errors (returned, not raised)
# ============================================================================


def test_validate_flags_top_level_non_object():
    """A top-level list (instead of an object) must return an error, not raise."""
    errors = utils.validate_matching_output([], {"p_1"}, {"gt_1"})  # type: ignore[arg-type]
    assert errors and "JSON object" in errors[0]


def test_validate_flags_bucket_with_wrong_type():
    """`matches` / `unmatched_pred` / `unmatched_gt` must be lists."""
    parsed = {"matches": "not-a-list", "unmatched_pred": [], "unmatched_gt": []}
    errors = utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"})
    assert any("matches" in e and "must be a list" in e for e in errors)


def test_validate_flags_non_dict_match_entry():
    """A string item inside `matches` (instead of a {pred_id, gt_id, reasoning} object)
    must surface as a validation error, not raise AttributeError."""
    parsed = {"matches": ["not-a-dict"], "unmatched_pred": [], "unmatched_gt": []}
    errors = utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"})
    assert any("matches[0]" in e and "must be an object" in e for e in errors)


def test_validate_flags_unhashable_id_in_unmatched():
    """A dict/list inside `unmatched_pred` would crash `set(observed)` with
    TypeError on unhashable types; we surface it as a validation error instead."""
    parsed = {"matches": [], "unmatched_pred": [{"oops": "object"}], "unmatched_gt": []}
    errors = utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"})
    assert any("unmatched_pred[0]" in e and "must be a string" in e for e in errors)


def test_validate_flags_non_string_match_id():
    """An object-valued `pred_id` / `gt_id` inside `matches` must surface as a
    validation error, not blow up the downstream set conversion."""
    parsed = {
        "matches": [{"pred_id": {"oops": 1}, "gt_id": "gt_1", "reasoning": ""}],
        "unmatched_pred": [],
        "unmatched_gt": [],
    }
    errors = utils.validate_matching_output(parsed, {"p_1"}, {"gt_1"})
    assert any("matches[0].pred_id" in e and "must be a string" in e for e in errors)
