"""Run limits: all default 0 (unlimited); once one is reached, no new children or
llm_query calls; the hidden budget asks before adding more."""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest

from clio_agent.hcm import limits
from clio_agent.hcm.prompts import agent_instructions


def guard(
    options: dict[str, Any] | None = None,
    *,
    depth: int = 0,
    spend: tuple[int, float] = (0, 0.0),
    ask: Any = None,
    state: limits.RunState | None = None,
) -> limits.Limits:
    run_limits = limits.checked(options or {})
    if state is None:
        state = limits.RunState(started=time.monotonic(), max_usd=run_limits["max_usd"])
    return limits.Limits(run_limits, state, depth=depth, spend=lambda: spend, ask=ask)


def test_every_limit_defaults_to_zero_and_zero_means_unlimited() -> None:
    assert limits.checked({}) == dict.fromkeys(limits.DEFAULTS, 0.0)
    g = guard(spend=(10**9, 10**6))
    for _ in range(100):
        g.before_children(50)
        g.before_llm_call()
    assert not g.stopped()
    with pytest.raises(ValueError, match="max_usd must be 0"):
        limits.checked({"max_usd": -1})


def test_per_agent_limits_refuse_only_that_call() -> None:
    g = guard({"max_children": 3, "max_fanout": 2, "max_depth": 2}, depth=1)
    g.before_children(2)
    with pytest.raises(limits.LimitReached, match="max_fanout"):
        g.before_children(3)
    with pytest.raises(limits.LimitReached, match="max_children"):
        g.before_children(2)  # 2 already made + 2 > 3
    g.before_children(1)
    assert not g.stopped()  # the rest of the run goes on
    deep = guard({"max_depth": 2}, depth=2)
    with pytest.raises(limits.LimitReached, match="max_depth"):
        deep.before_children(1)


def test_llm_calls_are_counted_across_the_whole_run() -> None:
    state = limits.RunState(started=time.monotonic(), max_usd=0)
    root = guard({"max_llm_calls": 3}, state=state)
    child = guard({"max_llm_calls": 3}, state=state, depth=1)
    root.before_llm_call()
    child.before_llm_call()
    child.before_llm_call()
    with pytest.raises(limits.LimitReached, match="max_llm_calls"):
        root.before_llm_call()
    # Once reached, every agent of the run is refused, children included.
    with pytest.raises(limits.LimitReached, match="max_llm_calls"):
        child.before_children(1)
    assert state.reached == {"limit": "max_llm_calls", "value": 3.0, "observed": 4}


def test_run_wide_limits_are_checked_time_then_tokens_then_cost() -> None:
    old = time.monotonic() - 100
    state = limits.RunState(started=old, max_usd=1.0)
    g = guard(
        {"max_wallclock_s": 10, "max_tokens": 5, "max_usd": 1.0}, spend=(50, 9.0), state=state
    )
    with pytest.raises(limits.LimitReached, match="max_wallclock_s"):
        g.before_llm_call()
    assert state.reached["limit"] == "max_wallclock_s"  # the first reached is the record
    tokens_first = guard({"max_tokens": 5, "max_usd": 1.0}, spend=(50, 9.0))
    with pytest.raises(limits.LimitReached, match="max_tokens"):
        tokens_first.before_children(1)


def test_budget_without_a_person_stops_at_the_limit() -> None:
    g = guard({"max_usd": 10}, spend=(0, 10.5))
    with pytest.raises(limits.LimitReached, match="max_usd"):
        g.before_llm_call()
    assert g.stopped()


@pytest.mark.parametrize(("answer", "added"), [("add $10", 10.0), ("add $5", 5.0)])
def test_budget_asks_and_continues_with_more(answer: str, added: float) -> None:
    asked: list[tuple[float, float]] = []

    def ask(usd: float, limit: float) -> float:
        asked.append((usd, limit))
        return limits.more_usd_from_answer(answer)

    g = guard({"max_usd": 10}, spend=(0, 10.2), ask=ask)
    g.before_llm_call()  # the person added budget: the call goes ahead
    assert asked == [(10.2, 10.0)]
    assert g.state.max_usd == 10 + added and g.state.usd_added == added
    assert not g.stopped()


def test_budget_stop_answer_stops_the_run() -> None:
    g = guard({"max_usd": 10}, spend=(0, 10.2), ask=lambda usd, limit: 0.0)
    with pytest.raises(limits.LimitReached, match="max_usd"):
        g.before_children(1)
    assert g.state.reached["limit"] == "max_usd"


def test_only_one_question_when_two_agents_reach_the_budget_together() -> None:
    state = limits.RunState(started=time.monotonic(), max_usd=10)
    questions: list[float] = []
    release = threading.Event()

    def ask(usd: float, limit: float) -> float:
        questions.append(usd)
        release.wait(5)
        return 10.0

    agents = [guard({"max_usd": 10}, spend=(0, 10.1), ask=ask, state=state) for _ in range(2)]
    errors: list[BaseException] = []

    def call(g: limits.Limits) -> None:
        try:
            g.before_llm_call()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=call, args=(g,)) for g in agents]
    for t in threads:
        t.start()
    time.sleep(0.2)
    release.set()
    for t in threads:
        t.join(5)
    assert len(questions) == 1 and not errors and state.max_usd == 20


def test_the_agent_is_never_told_its_budget() -> None:
    text = agent_instructions("context", can_delegate=True, output_chars=8000, policy="P1")
    for word in ("budget", "max_usd", "max_tokens", "limit of", "$"):
        assert word not in text


def test_small_caps_show_enough_digits() -> None:
    assert limits.money(10) == "$10.00"
    assert limits.money(0.012) == "$0.01"
    assert limits.money(0.001) == "$0.0010"
    assert limits.money(0) == "$0.00"


def _call(prompt: int, output: int, cost: float) -> dict[str, Any]:
    """One entry of a turn's live call list, as CLIO records it."""
    return {"usage": {"prompt_tokens": prompt, "completion_tokens": output}, "cost": cost}


def test_a_turns_live_calls_are_summed_like_clio_sums_a_turn() -> None:
    assert limits.ledger_usage([_call(100, 20, 0.5), _call(50, 10, 0.25)]) == (180, 0.75)
    assert limits.ledger_usage([]) == (0, 0.0)


class _Session:
    def __init__(self, sid: str, tokens: int, usd: float) -> None:
        self.id = sid
        self.usage_by_model = (
            {"claude_code/m": {"tokens_input": tokens, "cost_usd": usd}} if tokens else {}
        )


class _Sessions:
    def __init__(self, rows: list[_Session], children: dict[str, list[str]]) -> None:
        self.rows, self.children = rows, children

    def child_ids_by_parent(self) -> dict[str, list[str]]:
        return self.children

    def select(self, query: Any) -> list[_Session]:
        return [row for row in self.rows if row.id in query.ids]


def test_spend_counts_calls_still_in_flight_anywhere_in_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finished children count by CLIO's record; running agents by their live calls."""
    from types import SimpleNamespace

    from clio_agent.gact import context as gctx

    rows = [
        _Session("root", 0, 0.0),  # running: nothing recorded yet
        _Session("c0", 1000, 1.0),  # finished child
        _Session("c1", 0, 0.0),  # running child
    ]
    app = SimpleNamespace(state=SimpleNamespace(sessions=_Sessions(rows, {"root": ["c0", "c1"]})))
    monkeypatch.setattr(gctx, "active_app", lambda: app)
    live = {
        "root": [_call(300, 30, 0.3)],
        "c1": [_call(200, 20, 0.2), _call(100, 10, 0.1)],  # mid-run: two calls so far
        "c0": [_call(10, 1, 0.01)],  # finished: its record (larger) counts, not twice
    }
    tokens, usd = limits.run_spend("root", live)
    assert tokens == 330 + 1000 + 330
    assert usd == pytest.approx(0.3 + 1.0 + 0.3)
    # A running child CLIO does not list yet still counts.
    live["c9"] = [_call(5, 5, 0.05)]
    assert limits.run_spend("root", live)[1] == pytest.approx(1.65)


def test_refusal_says_whose_limit_it_is() -> None:
    agent = str(limits.LimitReached("max_children", 1, 2))
    run = str(limits.LimitReached("max_llm_calls", 1, 2))
    assert "your max_children limit" in agent and "the run reached" not in agent
    assert "the run reached its max_llm_calls limit" in run


def test_tokens_count_input_and_output_once() -> None:
    """CLIO's input already includes cached prompt tokens: they are not added again."""
    entry = {
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "cache_read_input_tokens": 800,
        },
        "cost": 0.01,
    }
    assert limits.ledger_usage([entry]) == (1050, 0.01)


def test_budget_keeps_room_for_one_more_call() -> None:
    """Spend 9.40 of 10 with calls of up to 0.70: the next call could pass the cap."""
    state = limits.RunState(started=time.monotonic(), max_usd=10)
    run_limits = limits.checked({"max_usd": 10})
    g = limits.Limits(
        run_limits, state, depth=0, spend=lambda: (0, 9.40), next_call_usd=lambda: 0.70
    )
    with pytest.raises(limits.LimitReached, match="max_usd"):
        g.before_llm_call()
    roomy = limits.Limits(
        run_limits,
        limits.RunState(started=time.monotonic(), max_usd=10),
        depth=0,
        spend=lambda: (0, 9.0),
        next_call_usd=lambda: 0.70,
    )
    roomy.before_llm_call()  # 9.70 < 10: there is room for one more call


def test_largest_single_call_of_the_run() -> None:
    live = {"a": [_call(10, 1, 0.02), _call(10, 1, 0.31)], "b": [_call(10, 1, 0.12)]}
    assert limits.largest_call_usd(live) == pytest.approx(0.31)
    assert limits.largest_call_usd({}) == 0.0
