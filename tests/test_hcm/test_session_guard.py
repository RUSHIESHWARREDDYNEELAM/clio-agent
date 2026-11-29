"""One HCM run per conversation, and never again once it ended.

Both cases were seen live on OOLONG: a cancelled child's notice woke the parent and a
NEW run started; and a run stopped from CLIO came back as the SAME run and replayed its
children (16 children for 10 pieces)."""

from __future__ import annotations

import json

import pytest

from clio_agent.hcm import store


class MemoryStore:
    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], bytes] = {}

    def put(self, kind: str, name: str, data: bytes) -> None:
        self.blobs[(kind, name)] = data

    def get(self, kind: str, name: str) -> bytes | None:
        return self.blobs.get((kind, name))


@pytest.fixture
def memory(monkeypatch: pytest.MonkeyPatch) -> MemoryStore:
    fake = MemoryStore()
    monkeypatch.setattr(store, "_store", fake)
    return fake


def test_a_new_conversation_may_run(memory: MemoryStore) -> None:
    assert store.may_run("sess_a", "run1") == (True, "")


def test_the_run_in_progress_may_be_re_attached(memory: MemoryStore) -> None:
    store.start_session("sess_a", "run1")
    assert store.may_run("sess_a", "run1") == (True, "")


def test_the_same_run_is_refused_after_it_was_stopped(memory: MemoryStore) -> None:
    """The live P2 case: stopped from CLIO, then brought back as the same run."""
    store.start_session("sess_a", "run1")
    store.end_session("sess_a", "run1")  # the flow exited: done, failed or stopped
    allowed, why = store.may_run("sess_a", "run1")
    assert not allowed and "already ended" in why


def test_a_different_run_in_the_same_conversation_is_refused(memory: MemoryStore) -> None:
    store.start_session("sess_a", "run1")
    allowed, why = store.may_run("sess_a", "run2")
    assert not allowed and "already ran HCM run run1" in why


def test_a_record_from_before_runs_were_marked_ended_counts_as_ended(
    memory: MemoryStore,
) -> None:
    """Conversations started by the earlier code hold a plain run id: never resume them."""
    memory.put("session", "sess_old", b"run_old")
    assert store.session_record("sess_old") == {"run": "run_old", "ended": True}
    assert store.may_run("sess_old", "run_old")[0] is False


def test_records_are_kept_per_conversation(memory: MemoryStore) -> None:
    store.start_session("sess_a", "run1")
    store.end_session("sess_a", "run1")
    assert store.may_run("sess_b", "run2") == (True, "")
    assert json.loads(memory.get("session", "sess_a")) == {"run": "run1", "ended": True}
