"""The app's quiet-step counts are shared by every session's agent thread.

Seen 2026-11-28 (HCM on OOLONG, dozens of agent sessions at once): one agent's cleanup
walked the counts while another session added its own, and the walking agent died with
"dictionary changed size during iteration".
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

from clio_agent.gact import working_state


class _SessionsThatGrowTheCounts:
    """``app.state.sessions``: looking a session up adds another session's count, as a
    second agent thread did in the middle of the cleanup."""

    def __init__(self, counts: dict[str, int], live: set[str]) -> None:
        self.counts, self.live, self.added = counts, live, 0

    def get(self, sid: str) -> Any:
        if self.added < 3:
            self.added += 1
            self.counts[f"new-{self.added}"] = 1
        return object() if sid in self.live else None


def test_a_count_added_during_the_cleanup_does_not_break_it() -> None:
    counts = {"live": 2, "deleted-1": 4, "deleted-2": 7}
    state = SimpleNamespace(plan_quiet_steps=counts)
    state.sessions = _SessionsThatGrowTheCounts(counts, live={"live"})
    app = SimpleNamespace(state=state)
    result = working_state._quiet_steps(app, None, "a-new-session")
    assert result is counts
    assert "live" in counts and "deleted-1" not in counts and "deleted-2" not in counts


def test_many_sessions_counting_at_once_never_raise() -> None:
    counts: dict[str, int] = {}
    state = SimpleNamespace(plan_quiet_steps=counts, sessions={})
    app = SimpleNamespace(state=state)
    errors: list[BaseException] = []

    def one_session(n: int) -> None:
        try:
            for step in range(200):
                sid = f"s{n}-{step}"
                state.sessions[sid] = object()
                working_state._quiet_steps(app, None, sid)
                with working_state._COUNTS_LOCK:
                    counts[sid] = counts.get(sid, 0) + 1
                state.sessions.pop(f"s{n}-{step - 5}", None)
        except BaseException as exc:  # noqa: BLE001 - the test reports any failure
            errors.append(exc)

    threads = [threading.Thread(target=one_session, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
