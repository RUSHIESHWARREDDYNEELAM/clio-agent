"""Run limits (design doc: "Run limits"; decided with the lead 2026-11-25).

Every limit uses CLIO's convention: it defaults to 0, which means unlimited, and each
one can be set as an option of the run.

* ``max_depth``: how many levels of children are allowed below the root.
* ``max_wallclock_s``: the time since the run started.
* ``max_tokens``: input and output tokens of every model call in the run.
* ``max_usd``: the list-price cost of every model call in the run (on a Claude
  subscription, Claude Code's API-equivalent price).
* ``max_llm_calls``: ``llm_query`` calls across the whole tree.
* ``max_children``: children one agent may create.
* ``max_fanout``: children per call (``rlm_query_batched``).

When a limit is set, the run-wide ones are checked in CLIO's order (time, then
tokens, then cost) and the first one reached is recorded with the run. Once a limit
is reached, new children and ``llm_query`` calls are refused, and agents answer with
what they have. The agent is never told its budget: it only sees the refusal.

The budget can be hidden and extended: when ``max_usd`` is reached and the run may
ask (``ask_more_usd``), the person is asked whether to add $10 or $5 and continue;
the run waits for the answer, then continues with the larger limit or stops. A run
nobody watches (the OOLONG runner) does not ask: it stops at the limit.

Tokens and cost come from CLIO's own records, counted across the whole run while it
runs: for every session in the run's tree, the larger of what CLIO has recorded for it
and what its turn's live call list (CLIO's ``turn_lm_ledger``, which grows with every
model call) holds so far. So calls still in flight in other agents count too.

The budget also keeps room for one more call: a new child or ``llm_query`` call is
refused (or the person asked) when the spend so far plus the most expensive single call
of the run so far would reach ``max_usd``, so a new call is not started only to go over
it. What can still pass the cap: a call more expensive than any before it, and the few
steps an agent takes after a refusal to answer with what it has.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

#: Every limit and its default: 0 = unlimited.
DEFAULTS: dict[str, float] = {
    "max_depth": 0,
    "max_wallclock_s": 0,
    "max_tokens": 0,
    "max_usd": 0,
    "max_llm_calls": 0,
    "max_children": 0,
    "max_fanout": 0,
}

#: Limits of one agent (the rest of the run goes on); the others are run-wide.
AGENT_LIMITS = ("max_depth", "max_fanout", "max_children")

#: What the person may add when ``max_usd`` is reached.
MORE_USD = {"add $10": 10.0, "add $5": 5.0}
ASK_OPTIONS = ["Add $10", "Add $5", "Stop here"]


class LimitReached(RuntimeError):
    """A limit refused a new child or ``llm_query`` call; the agent sees this message."""

    def __init__(self, limit: str, value: float, observed: float) -> None:
        self.limit, self.value, self.observed = limit, value, observed
        if limit in AGENT_LIMITS:  # this agent's own limit: the rest of the run goes on
            message = (
                f"refused: this call is over your {limit} limit, so it cannot start. "
                "Answer with what you have, or do this part yourself."
            )
        else:
            message = (
                f"refused: the run reached its {limit} limit, so no new children or "
                "llm_query calls can start. Answer with what you have."
            )
        super().__init__(message)

    def record(self) -> dict[str, Any]:
        return {"limit": self.limit, "value": self.value, "observed": self.observed}


@dataclass
class RunState:
    """What every agent of one run shares (they all run in this CLIO process)."""

    started: float
    max_usd: float
    llm_calls: int = 0
    #: The first limit reached, recorded once for the run.
    reached: dict[str, Any] | None = None
    usd_added: float = 0.0
    #: Each running agent's session id -> its turn's live call list (CLIO's
    #: ``turn_lm_ledger``), so spend counts calls still in flight anywhere in the run.
    live: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    asking: threading.Lock = field(default_factory=threading.Lock)


_RUNS: dict[str, RunState] = {}
_RUNS_LOCK = threading.Lock()


def run_state(run_id: str, *, max_usd: float = 0.0) -> RunState:
    """The run's shared state, created by its first agent (the root)."""
    with _RUNS_LOCK:
        state = _RUNS.get(run_id)
        if state is None:
            state = _RUNS[run_id] = RunState(started=time.monotonic(), max_usd=float(max_usd))
        return state


def forget(run_id: str) -> None:
    with _RUNS_LOCK:
        _RUNS.pop(run_id, None)


def checked(options: dict[str, Any]) -> dict[str, float]:
    """The run's limits from its options: numbers, never negative, 0 when not set."""
    limits: dict[str, float] = {}
    for name, default in DEFAULTS.items():
        value = float(options.get(name, default) or 0)
        if value < 0:
            raise ValueError(f"{name} must be 0 (unlimited) or more, not {value:g}")
        limits[name] = value
    return limits


class Limits:
    """The limits one agent checks before it starts children or ``llm_query`` calls.

    ``spend`` returns the run's (tokens, usd) so far; ``ask`` asks the person whether to
    add budget (returns the dollars to add, 0 to stop), or is ``None`` when nobody
    can be asked.
    """

    def __init__(
        self,
        limits: dict[str, float],
        state: RunState,
        *,
        depth: int,
        spend: Callable[[], tuple[int, float]],
        ask: Callable[[float, float], float] | None = None,
        next_call_usd: Callable[[], float] = lambda: 0.0,
    ) -> None:
        self.limits = limits
        self.state = state
        self.depth = depth
        self.spend = spend
        self.ask = ask
        #: What one more model call may cost (the largest single call so far): the
        #: budget stops before a call that could go over it, not only after.
        self.next_call_usd = next_call_usd
        self.children = 0

    # ------------------------------------------------------------------ checks
    def before_children(self, count: int) -> None:
        """Before ``count`` new children start (one ``rlm_query`` or one batch)."""
        self._run_wide()
        if self.limits["max_depth"] and self.depth + 1 > self.limits["max_depth"]:
            self._reach("max_depth", self.limits["max_depth"], self.depth + 1)
        if self.limits["max_fanout"] and count > self.limits["max_fanout"]:
            self._reach("max_fanout", self.limits["max_fanout"], count)
        if self.limits["max_children"] and self.children + count > self.limits["max_children"]:
            self._reach("max_children", self.limits["max_children"], self.children + count)
        self.children += count

    def before_llm_call(self) -> None:
        """Before one ``llm_query`` call."""
        self._run_wide()
        limit = self.limits["max_llm_calls"]
        with self.state.lock:
            if limit and self.state.llm_calls + 1 > limit:
                observed = self.state.llm_calls + 1
            else:
                self.state.llm_calls += 1
                return
        self._reach("max_llm_calls", limit, observed)

    def check_run(self) -> None:
        """Only the run-wide limits (time, tokens, cost): before each code-split child."""
        self._run_wide()

    def stopped(self) -> bool:
        """Whether the run has reached a run-wide limit (no more model calls)."""
        return self.state.reached is not None

    # ------------------------------------------------------------------ helpers
    def _run_wide(self) -> None:
        """Time, then tokens, then cost (CLIO's order); a reached limit stays reached."""
        reached = self.state.reached
        if reached is not None:
            raise LimitReached(reached["limit"], reached["value"], reached["observed"])
        if self.limits["max_wallclock_s"]:
            elapsed = time.monotonic() - self.state.started
            if elapsed >= self.limits["max_wallclock_s"]:
                self._reach("max_wallclock_s", self.limits["max_wallclock_s"], round(elapsed, 1))
        if not (self.limits["max_tokens"] or self.state.max_usd):
            return
        tokens, usd = self.spend()
        if self.limits["max_tokens"] and tokens >= self.limits["max_tokens"]:
            self._reach("max_tokens", self.limits["max_tokens"], tokens)
        if self.state.max_usd and usd + self.next_call_usd() >= self.state.max_usd:
            self._budget_reached(usd)

    def _budget_reached(self, usd: float) -> None:
        """``max_usd`` reached: ask the person once (others wait), or stop."""
        if self.ask is None:
            self._reach("max_usd", self.state.max_usd, round(usd, 4))
        with self.state.asking:  # one question at a time; the rest wait for its answer
            if self.state.reached is not None:
                self._run_wide()
            if usd + self.next_call_usd() < self.state.max_usd:  # budget added meanwhile
                return
            more = float(self.ask(usd, self.state.max_usd) or 0)
            if more <= 0:
                self._reach("max_usd", self.state.max_usd, round(usd, 4))
            with self.state.lock:
                self.state.max_usd += more
                self.state.usd_added += more

    def _reach(self, limit: str, value: float, observed: float) -> None:
        error = LimitReached(limit, value, observed)
        if limit in AGENT_LIMITS:
            raise error  # this agent's limit: the rest of the run goes on
        with self.state.lock:
            if self.state.reached is None:  # the first run-wide limit is the run's record
                self.state.reached = error.record()
            first = self.state.reached
        raise LimitReached(first["limit"], first["value"], first["observed"])


def more_usd_from_answer(answer: Any) -> float:
    """The dollars a person's answer adds (0 = stop)."""
    return MORE_USD.get(str(answer or "").strip().lower(), 0.0)


def money(amount: float) -> str:
    """Dollars for the person: cents normally, more digits for amounts under a cent."""
    return f"${amount:,.2f}" if abs(amount) >= 0.01 or amount == 0 else f"${amount:.4f}"


def register_live_calls(state: RunState, session: str) -> None:
    """Let the run see this agent's model calls while they happen (its turn's ledger)."""
    from clio_agent.runtime import turn_lm_ledger  # noqa: PLC0415

    ledger = turn_lm_ledger._LEDGER.get()  # noqa: SLF001 - the turn's live call list
    if ledger is not None and session:
        with state.lock:
            state.live[session] = ledger


def ledger_usage(ledger: list[dict[str, Any]]) -> tuple[int, float]:
    """Tokens and USD of one turn's calls so far, summed the way CLIO sums a turn."""
    import contextvars as cv  # noqa: PLC0415

    from clio_agent.gact.usage import _usage_from_turn_calls  # noqa: PLC0415
    from clio_agent.runtime import turn_lm_ledger  # noqa: PLC0415

    def read() -> dict[str, Any]:
        turn_lm_ledger._LEDGER.set(ledger)  # noqa: SLF001 - in this throwaway context only
        return _usage_from_turn_calls(0)

    usage = cv.Context().run(read)
    # CLIO's "input" already includes the cached prompt tokens (cache_read and
    # cache_write are parts of it), so input + output is every token of the calls.
    tokens = int(usage.get("input", 0) or 0) + int(usage.get("output", 0) or 0)
    return tokens, float(usage.get("cost_usd", 0.0) or 0.0)


def run_spend(root_session: str, live: dict[str, list[dict[str, Any]]]) -> tuple[int, float]:
    """Tokens and USD of the run so far, across its whole session tree: for each session,
    the larger of CLIO's record and its turn's live call list (calls still in flight)."""
    from clio_agent.gact import context as gctx  # noqa: PLC0415
    from clio_agent.gact.fleet.spend import session_spend, session_tree  # noqa: PLC0415
    from clio_agent.gact.session_records import PageQuery  # noqa: PLC0415

    live = dict(live)
    tokens, usd = 0, 0.0
    seen: set[str] = set()
    app = gctx.active_app()
    if app is not None and root_session:
        ids = frozenset(session_tree(app, root_session))
        for session in app.state.sessions.select(PageQuery(archived=None, ids=ids)):
            sid = str(getattr(session, "id", ""))
            per_model, _ = session_spend(session)
            rec_tokens = sum(
                s.tokens_input + s.tokens_output
                for s in per_model.values()  # input has the cache
            )
            rec_usd = sum(s.cost_usd for s in per_model.values())
            led_tokens, led_usd = ledger_usage(live[sid]) if sid in live else (0, 0.0)
            tokens += max(rec_tokens, led_tokens)
            usd += max(rec_usd, led_usd)
            seen.add(sid)
    for sid, ledger in live.items():  # running agents CLIO has not listed yet
        if sid not in seen:
            led_tokens, led_usd = ledger_usage(ledger)
            tokens += led_tokens
            usd += led_usd
    return tokens, usd


def largest_call_usd(live: dict[str, list[dict[str, Any]]]) -> float:
    """The cost of the most expensive single model call so far in the run's live turns:
    the room the budget keeps for one more call."""
    largest = 0.0
    for ledger in list(live.values()):
        for entry in list(ledger):
            _, usd = ledger_usage([entry])
            largest = max(largest, usd)
    return largest
