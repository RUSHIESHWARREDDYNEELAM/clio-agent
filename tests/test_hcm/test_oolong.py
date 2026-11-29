"""OOLONG for HCM: the scorer (OOLONG's own), the question input, and the runner's pieces."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clio_agent.hcm import split
from clio_agent.hcm.bench import oolong, run


def test_exact_match_answers_score_one_or_zero() -> None:
    assert oolong.score("['numeric value']", "ANSWER_TYPE.LABEL", "Label: numeric value")[0] == 1
    assert oolong.score("['location']", "ANSWER_TYPE.LABEL", "Label: entity")[0] == 0


def test_numeric_answers_get_partial_credit() -> None:
    """Design doc: 0.75 to the power of |gold - answer|; off by one scores 0.75."""
    assert oolong.score("[12]", "ANSWER_TYPE.NUMERIC", "Answer: 12")[0] == 1
    assert oolong.score("[12]", "ANSWER_TYPE.NUMERIC", "Answer: 13")[0] == pytest.approx(0.75)
    assert oolong.score("[12]", "ANSWER_TYPE.NUMERIC", "Answer: 10")[0] == pytest.approx(0.5625)
    assert oolong.score("[12]", "ANSWER_TYPE.NUMERIC", "Answer: twelve")[0] == 0


def test_comparison_answers_match_the_upstream_wordings() -> None:
    gold = "['more common than']"
    out = "Answer: numeric value is more common than location"
    assert oolong.score(gold, "ANSWER_TYPE.COMPARISON", out)[0] == 1


def test_the_question_goes_in_as_context_question_and_options() -> None:
    row = {"context_window_text": "Date: x || Instance: y", "question": "Which label?"}
    request = oolong.request(row, {"policy": "P3", "max_usd": 10})
    text = json.dumps(request)
    given = split.root_request(text)
    assert given == {
        "context": "Date: x || Instance: y",
        "question": "Which label?",
        "options": {"policy": "P3", "max_usd": 10},
    }
    # Any other input is not mistaken for a request.
    assert split.root_request("plain text") is None
    assert split.root_request('{"context": "only context"}') is None
    assert split.root_request(json.dumps({"nodes": [], "edges": []})) is None


def test_question_selection() -> None:
    assert run.question_ids("0-2", 50) == [0, 1, 2]
    assert run.question_ids("1,4,7", 50) == [1, 4, 7]
    assert run.question_ids("all", 3) == [0, 1, 2]
    with pytest.raises(SystemExit):
        run.question_ids("49-50", 50)


def test_finished_runs_are_not_run_again(tmp_path: Path) -> None:
    out = tmp_path / "results.jsonl"
    out.write_text(
        json.dumps({"question": 0, "condition": "P1"})
        + "\n"
        + json.dumps({"question": 0, "condition": "direct"})
        + "\n",
        encoding="utf-8",
    )
    assert run.done_keys(out) == {(0, "P1"), (0, "direct")}
    assert run.done_keys(tmp_path / "missing.jsonl") == set()


def test_summary_averages_per_condition() -> None:
    rows = [
        {
            "condition": "P1",
            "score": 1.0,
            "official_score": 1.0,
            "tokens": 100,
            "cost_usd": 0.1,
            "wall_s": 10.0,
        },
        {
            "condition": "P1",
            "score": 0.5,
            "official_score": 0.0,
            "tokens": 300,
            "cost_usd": 0.3,
            "wall_s": 30.0,
        },
        {"condition": "direct", "score": 0.0, "tokens": 50, "cost_usd": 0.05, "wall_s": 5.0},
    ]
    table = run.summarize(rows)
    # score (the answer line) and official (OOLONG's parser on the whole reply)
    assert "P1           2  0.750    0.500        200   0.2000    20.0" in table
    assert "direct       1  0.000    0.000         50   0.0500     5.0" in table
    assert "official: OOLONG's parser" in table


def test_the_cached_rows_are_the_50_trec_coarse_questions() -> None:
    path = oolong._cache_path("validation", "trec_coarse", 131_072)
    if not path.exists():
        pytest.skip("OOLONG cache not present on this machine")
    rows = oolong.load_rows("validation", "trec_coarse", 131_072)
    assert len(rows) == 50
    assert {r["context_window_id"] for r in rows} == {6, 8}  # two windows of 25


def test_the_answer_line_is_scored_not_a_colon_in_the_explanation() -> None:
    """Seen on OOLONG q0: a right answer followed by an explanation with colons scored
    0, because OOLONG's parser takes the text after the last colon."""
    reply = (
        "Label: numeric value\n\nCounts across all 3182 questions: entity 600, "
        "numeric value 402. Method: an LLM classified each question."
    )
    assert oolong.score("['numeric value']", "ANSWER_TYPE.LABEL", reply)[0] == 0  # upstream
    line = oolong.answer_line(reply)
    assert line == "Label: numeric value"
    assert oolong.score("['numeric value']", "ANSWER_TYPE.LABEL", line)[0] == 1
    assert oolong.answer_line("**Answer:** 12") == "Answer: 12"
    assert oolong.answer_line("just 12") == "just 12"  # no answer line: scored whole


def test_saved_runs_can_be_scored_again(tmp_path: Path) -> None:
    out = tmp_path / "r.jsonl"
    saved = {
        "question": 0,
        "condition": "P1",
        "gold": "['numeric value']",
        "answer_type": "ANSWER_TYPE.LABEL",
        "answer": "Label: numeric value\n\nNote: counted with code.",
        "score": 0.0,
        "tokens": 1,
        "cost_usd": 0.0,
        "wall_s": 1.0,
    }
    out.write_text(json.dumps(saved) + "\n", encoding="utf-8")
    rows = run.rescore(out)
    assert rows[0]["score"] == 1.0 and rows[0]["scored_line"] == "Label: numeric value"
    assert json.loads(out.read_text().splitlines()[0])["score"] == 1.0
