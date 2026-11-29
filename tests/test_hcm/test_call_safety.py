"""What keeps one bad model call from costing a run (2026-11-26, after the RLM repo).

Seen on OOLONG: a call that loops until the model's own output limit, a call that
hangs for minutes, one failed call losing a whole batch, a child that dies and loses
all its work, and a child task saved inside the writer's ``submit`` text.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from clio_agent.hcm import agent, store
from tests._scripted_engine import Reply, calls
from tests.test_hcm.test_flow_scripted import (  # noqa: F401 - hcm_app is a fixture
    ROOT_TASK,
    _run,
    _tool_results,
    hcm_app,
)


def _flow_module() -> Any:
    import importlib.util  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    import clio_agent  # noqa: PLC0415

    path = Path(clio_agent.__file__).parent / "plugins/builtin/hcm/ai.iowarp.clio/flows/hcm.py"
    spec = importlib.util.spec_from_file_location("hcm_flow_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


# --- the answer of a call that wrote its submit call as text ---------------------


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        (
            '::submit{"answer": "Count the items.", "assignment_disposition": "complete"}',
            "Count the items.",
        ),
        ('submit{"answer": "x"}', "x"),
        ("Count the items.", "Count the items."),
        ("::submit{not json", "::submit{not json"),
    ],
)
def test_a_submit_written_as_text_gives_its_answer(text: str, answer: str) -> None:
    assert agent.unwrapped_answer(text) == answer


class MemoryStore:
    def __init__(self) -> None:
        self.blobs: dict[tuple[str, str], bytes] = {}

    def put(self, kind: str, name: str, data: bytes) -> None:
        self.blobs[(kind, name)] = data

    def get(self, kind: str, name: str) -> bytes | None:
        return self.blobs.get((kind, name))


def test_a_child_task_saved_inside_submit_text_is_reused_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    memory = MemoryStore()
    monkeypatch.setattr(store, "_store", memory)
    memory.put("child_task", "k", b'::submit{"answer": "Count the items in your piece."}')
    assert store.saved_child_task("k") == "Count the items in your piece."


def test_progress_is_kept_per_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store, "_store", MemoryStore())
    assert store.progress("r1", "root/c0") == {}
    store.put_progress("r1", "root/c0", {"step": 2, "output": "counts: 3"})
    assert store.progress("r1", "root/c0")["output"] == "counts: 3"
    assert store.progress("r1", "root/c1") == {}


# --- a time limit per model call -------------------------------------------------


class SlowLM:
    """An LM whose calls take the given times, one per try (seconds)."""

    model = "scripted/slow"

    def __init__(self, *delays: float) -> None:
        self.delays = list(delays)
        self.tries = 0
        self.finished = 0

    async def acall(self, request: Any = None, **_: Any) -> str:
        import anyio  # noqa: PLC0415

        delay = self.delays[min(self.tries, len(self.delays) - 1)]
        self.tries += 1
        await anyio.sleep(delay)
        self.finished += 1
        return f"reply after {delay:g} s"


def _call(lm: Any) -> Any:
    import anyio  # noqa: PLC0415

    return anyio.run(lm.acall, "request")


def test_a_call_within_its_time_limit_returns_its_reply() -> None:
    lm = SlowLM(0)
    assert _call(agent._with_time_limit(lm, 5)) == "reply after 0 s"
    assert lm.tries == 1


def test_a_call_that_runs_out_of_time_is_sent_once_more() -> None:
    lm = SlowLM(3, 0)
    started = time.monotonic()
    assert _call(agent._with_time_limit(lm, 0.2)) == "reply after 0 s"
    assert lm.tries == 2 and time.monotonic() - started < 2


def test_a_call_out_of_time_on_every_try_fails_and_is_cancelled() -> None:
    lm = SlowLM(3)
    started = time.monotonic()
    with pytest.raises(agent.CallTimeout, match="longer than 0.2 s on each of 2 tries"):
        _call(agent._with_time_limit(lm, 0.2))
    assert lm.tries == 2
    assert lm.finished == 0  # cancelled, not left running
    assert time.monotonic() - started < 2


def test_the_time_limit_leaves_the_original_model_as_it_was() -> None:
    lm = SlowLM(0)
    timed = agent._with_time_limit(lm, 5)
    assert timed is not lm and timed.model == lm.model
    assert type(lm).acall is SlowLM.acall and "acall" not in vars(lm)


# --- a reply cap per llm_query ----------------------------------------------------


def test_the_reply_cap_builds_the_same_model_with_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import dataclass  # noqa: PLC0415

    @dataclass(frozen=True)
    class Config:
        provider: str = "claude_code"
        provider_id: str = "claude_code"
        model: str = "claude-haiku-5-5"
        max_tokens: int = 0

    built: list[Any] = []

    def fake_lm(config: Any) -> Any:
        built.append(config)
        return SimpleNamespace(config=config)

    monkeypatch.setattr("clio_agent.lm.hooked_lm.create_hooked_lm", fake_lm)
    monkeypatch.setattr("clio_agent.config.create_chat_adapter", lambda config: "adapter")
    monkeypatch.setattr(agent, "_capped_lms", {})
    lm = SimpleNamespace(_clio_provider_config=Config())
    capped, adapter = agent._with_output_cap(lm, None, 4096)
    assert capped.config.max_tokens == 4096 and capped.config.model == "claude-haiku-5-5"
    assert adapter == "adapter"
    agent._with_output_cap(lm, None, 4096)
    assert len(built) == 1  # built once per model and cap, then reused


def test_a_model_clio_did_not_build_is_used_as_it_is() -> None:
    lm = SimpleNamespace()
    assert agent._with_output_cap(lm, "a", 4096) == (lm, "a")


# --- what a child sends up --------------------------------------------------------


def test_a_long_child_answer_is_cut_with_a_note() -> None:
    flow = _flow_module()
    assert flow._cut("short", 20) == "short"
    assert flow._cut("x" * 50, 0) == "x" * 50
    cut = flow._cut("x" * 50, 20)
    assert cut.startswith("x" * 20) and "50 characters" in cut


# --- the whole flow: one failed call, one child that dies --------------------------

BATCH_CODE = (
    "res = llm_query_batched(['say A please', 'FAIL please', 'say C please'])\n"
    "print('BATCH', res)\n"
    "r = rlm_query('a child that dies', 'x y z')\n"
    "print('CHILD', r.get('failed'), r.get('partial_answer'))"
)


def _fails(_request: Any) -> Reply:
    raise RuntimeError("scripted model failure")


def _dies_after_one_step() -> Any:
    replies = [calls(("python", {"code": "print('PARTIAL WORK 42')"}), text="Working.")]

    def route(_request: Any) -> Reply:
        if replies:
            return replies.pop(0)
        raise RuntimeError("scripted child failure")

    return route


def _failure_routes() -> dict[str, Any]:
    return {
        ROOT_TASK: [
            calls(("python", {"code": BATCH_CODE}), text="Batch, then one child."),
            calls(("submit", {"answer": "done"})),
        ],
        "say A please": [calls(("submit", {"answer": "A"}))],
        "say C please": [calls(("submit", {"answer": "C"}))],
        "FAIL please": _fails,
        "a child that dies": _dies_after_one_step(),
    }


@pytest.mark.parametrize("hcm_app", [_failure_routes()], indirect=True)
def test_a_failed_call_keeps_its_slot_and_a_dead_child_sends_up_its_last_output(
    hcm_app: tuple[TestClient, Any],  # noqa: F811 - the fixture imported above
) -> None:
    client, engine = hcm_app
    assert "done" in _run(client, "hcmp1")
    printed = _tool_results(engine.by_route[ROOT_TASK][1])
    # The batch kept A and C, in order, with the failure in its own slot.
    assert "BATCH ['A', '[error: " in printed and "'C']" in printed
    # The child that died sent up what its last code step printed.
    assert "CHILD True PARTIAL WORK 42" in printed


# --- a tool call written as text is not an answer (2026-11-28, q25 P1) ------------


@pytest.mark.parametrize(
    ("text", "markup"),
    [
        ("\n<invoke_tool>\n</invoke_tool>", True),
        ("I'll start by checking `data`.\n\n<invoke_me>\n</invoke_me>", True),
        ('<function_calls><invoke name="python"></invoke></function_calls>', True),
        # Seen in the 50-question run: a tag left open, and a reply cut off inside one.
        ("I'll search the string.\n\n\n<invoke:python\nimport re\nprint(len(data))", True),
        ("Next I'll parse them in code.\n\n\n<invoke^C", True),
        ("Label: entity", False),
        ("Use the parameter list in the call.", False),
        ("The invoker of the spell is a wizard.", False),
        ("a <b>bold</b> word in HTML", False),
        ("Answer: location is less common than numeric value", False),
        ("x < 3 and y > 2", False),
    ],
)
def test_a_tool_call_written_as_text_is_recognised(text: str, markup: bool) -> None:
    assert agent.is_tool_markup(text) is markup


MARKUP_ROOT_CODE = (
    "a = rlm_query('a child that writes a tag once', 'x')\n"
    "print('ONCE', a.get('failed'), a['answer'])\n"
    "b = rlm_query('a child that only writes tags', 'y')\n"
    "print('ALWAYS', b.get('failed'), b['answer'][:40])"
)


def _markup_routes() -> dict[str, Any]:
    return {
        ROOT_TASK: [
            calls(("python", {"code": MARKUP_ROOT_CODE}), text="Two children."),
            calls(("submit", {"answer": "done"})),
        ],
        "a child that writes a tag once": [
            Reply(text="\n<invoke_tool>\n</invoke_tool>"),
            calls(("submit", {"answer": "FIXED 7"})),
        ],
        "a child that only writes tags": [
            Reply(text="<invoke_tool></invoke_tool>"),
            Reply(text="<invoke_me></invoke_me>"),
        ],
    }


@pytest.mark.parametrize("hcm_app", [_markup_routes()], indirect=True)
def test_a_tool_call_written_as_text_gets_one_more_turn_then_fails_the_agent(
    hcm_app: tuple[TestClient, Any],  # noqa: F811 - the fixture imported above
) -> None:
    client, engine = hcm_app
    assert "done" in _run(client, "hcmp1")
    printed = _tool_results(engine.by_route[ROOT_TASK][1])
    # One more turn, with the note, and the child's answer is its submit.
    assert "ONCE None FIXED 7" in printed
    retry = engine.by_route["a child that writes a tag once"][1]
    texts = ["".join(str(getattr(p, "text", "")) for p in m.parts) for m in retry.messages]
    assert any(agent.MARKUP_NOTE in t for t in texts)
    # The second turn continues the first: the tag the child wrote is in its context.
    assert any("<invoke_tool>" in t for t in texts)
    # Tags on both turns: the child failed, and its parent was told so.
    assert "ALWAYS True [no result" in printed
