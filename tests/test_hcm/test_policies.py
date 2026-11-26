"""The three context policies: what comes back to the parent with a child's answer."""

from __future__ import annotations

from typing import Any

import dspy
import pytest

from clio_agent.hcm import policies, store
from clio_agent.hcm.agent import plain_call
from clio_agent.hcm.prompts import agent_instructions
from tests._scripted_engine import calls, scripted_lm

RUN = "flowrun_test"
TRANSCRIPT = "# Agent root/c0\n\n## Task\nCount the fruits.\n\n## Answer\n6"


class MemoryStore:
    """Stands in for the ClioCoreStore: put/get by (kind, name)."""

    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], bytes] = {}

    def put(self, kind: str, name: str, data: bytes) -> None:
        self.blobs[(kind, name)] = data

    def get(self, kind: str, name: str) -> bytes | None:
        return self.blobs.get((kind, name))


@pytest.fixture
def memory_store(monkeypatch: pytest.MonkeyPatch) -> MemoryStore:
    fake = MemoryStore()
    monkeypatch.setattr(store, "_store", fake)
    store.put("transcript", RUN, "root/c0", TRANSCRIPT)
    store.put("summary", RUN, "root/c0", "It counted 6 fruits with code.")
    return fake


def test_p1_sends_the_whole_transcript(memory_store: Any) -> None:
    assert policies.returned_with_answer("P1", RUN, "root/c0") == {"history": TRANSCRIPT}


def test_p2_sends_the_summary(memory_store: Any) -> None:
    assert policies.returned_with_answer("P2", RUN, "root/c0") == {
        "summary": "It counted 6 fruits with code."
    }


def test_p3_sends_a_pointer_that_load_reads_in_full(memory_store: Any) -> None:
    returned = policies.returned_with_answer("P3", RUN, "root/c0")
    assert returned == {"pointer": f"transcript:{RUN}/root/c0"}
    assert store.load(returned["pointer"], RUN) == TRANSCRIPT
    # Only this run's records can be loaded, and only real pointers.
    with pytest.raises(KeyError):
        store.load(returned["pointer"], "flowrun_other")
    with pytest.raises(KeyError):
        store.load("not a pointer", RUN)


def test_every_policy_is_checked() -> None:
    assert policies.checked("p3") == "P3"
    with pytest.raises(ValueError, match="P1, P2, P3"):
        policies.checked("P4")
    # No default: a run that does not choose a policy is refused.
    for missing in ("", None):
        with pytest.raises(ValueError, match="needs a context policy"):
            policies.checked(missing)


def test_the_parent_is_told_what_comes_back() -> None:
    def text(policy: str) -> str:
        return agent_instructions("context", can_delegate=True, output_chars=8000, policy=policy)

    assert '"history"' in text("P1") and "load(" not in text("P1")
    assert '"summary"' in text("P2") and "load(" not in text("P2")
    assert '"pointer"' in text("P3") and "load(pointer)" in text("P3")
    # An agent that may not create children is told nothing about results.
    leaf = agent_instructions("data", can_delegate=False, output_chars=8000, policy="P3")
    assert "pointer" not in leaf


@pytest.mark.usefixtures("clio_core_plane")
def test_p2_summary_is_a_separate_model_call_on_the_transcript() -> None:
    lm, engine = scripted_lm([calls(("submit", {"answer": "It counted 6 fruits."}))])
    with dspy.context(lm=lm):
        summary, model = plain_call(
            policies.summary_prompt(TRANSCRIPT), scope="hcm/test/root/c0/summary"
        )
    assert (summary, model) == ("It counted 6 fruits.", "scripted/model")
    request = engine.requests[0]
    sent = "\n".join(
        str(getattr(part, "text", "")) for message in request.messages for part in message.parts
    )
    assert "Summarize what the agent did" in sent and "Count the fruits." in sent
    assert {tool.name for tool in request.tools} == {"submit"}
