"""The whole ``hcm`` flow on CLIO's real task layer, on a scripted model: no tokens.

CLIO's flow test harness (``tests.test_flows.conftest``) runs flows on the real task
layer, so ``rlm_query`` starts real CLIO child tasks and the records go to CLIO Core.
The model is scripted per agent: each agent's replies are chosen by its task (the first
message of its own context), so the root, each child and each P2 summary call get their
own script whatever order they run in.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

import dspy
import pytest
from dspy.lm15 import Request, Response
from fastapi.testclient import TestClient

from clio_agent.gact.app import build_app
from tests._plugin_fixtures import custom_marketplace
from tests._scripted_engine import (
    MODEL,
    AsyncScriptedEngine,
    Reply,
    ScriptedEngine,
    _reply,
    calls,
)
from tests.test_flows.conftest import (
    FakeHost,
    ScriptedFlowModule,
    assistant_messages,
    new_session,
    post,
    text_of,
    wait_until,
)

AGENTS = """
from clio_agent.sdk import Agent, Flow


def _agent(agent_id, policy, **extra):
    options = {"policy": policy} if policy else {}
    options.update(extra)
    if policy == "P2":
        options["summary_model"] = ""
    return type(
        agent_id.title(),
        (Agent,),
        {
            "id": agent_id,
            "version": "1.0.0",
            "role": "an HCM test agent",
            "flow": Flow("hcm", **options),
            "plugins": Agent.plugins + ["hcm"],
            "__module__": __name__,
        },
    )


HcmP1 = _agent("hcmp1", "P1")
HcmP2 = _agent("hcmp2", "P2")
HcmP3 = _agent("hcmp3", "P3")
HcmNoPolicy = _agent("hcmnopolicy", "")
HcmFanout = _agent("hcmfanout", "P1", max_fanout=1)
HcmP2Limited = _agent("hcmp2limited", "P2", max_llm_calls=1)
HcmCodeSplit = _agent("hcmcodesplit", "P1", chunk_chars=40)
HcmCodeSplitP2 = _agent("hcmcodesplitp2", "P2", chunk_chars=40)
"""

PROMPT = "Fruits: apple, banana, cherry. Vegetables: carrot, beet. How many of each?"
ROOT_TASK = "Answer the question asked in `context`."

ROOT_CODE = (
    "res = rlm_query_batched(['count fruits', 'count vegetables'], "
    "['apple, banana, cherry', 'carrot, beet'])\n"
    "print('KEYS', [sorted(r) for r in res])\n"
    "print('ANSWERS', [r['answer'] for r in res])\n"
    "extra = [r.get('history') or r.get('summary') or load(r['pointer']) for r in res]\n"
    "print('EXTRA', [x[:15] for x in extra])"
)


class TaskRoutedEngine(ScriptedEngine):
    """Replies chosen by the agent's task: the first user message of its context."""

    def __init__(self, routes: dict[str, Any]) -> None:
        super().__init__([])
        # A route is a list of replies in order, or a function of the request (for
        # children that share one task and run in parallel: the reply then depends on
        # what that child's own code printed, not on arrival order).
        self.routes = {
            key: script if callable(script) else list(script) for key, script in routes.items()
        }
        self.by_route: dict[str, list[Request]] = {key: [] for key in routes}
        self._route_lock = threading.Lock()

    @staticmethod
    def task_of(request: Request) -> str:
        for message in request.messages:
            if message.role == "user":
                return "".join(str(getattr(p, "text", "")) for p in message.parts)
        return ""

    def _next(self, request: Request) -> Response:
        task = self.task_of(request)
        route = next((key for key in self.routes if key in task), None)
        if route is None:
            raise AssertionError(f"no script for an agent whose task is {task[:120]!r}")
        with self._route_lock:
            self.requests.append(request)
            seen = self.by_route[route]
            seen.append(request)
            index = len(seen) - 1
        script = self.routes[route]
        if callable(script):
            reply = script(request)
        elif route.startswith("Summarize"):
            reply = script[index % len(script)]
        else:
            reply = script[index]
        return _reply(request, reply, f"{route[:8].replace(' ', '_')}_{index}")


def _routes() -> dict[str, list[Reply]]:
    return {
        # P2's summary calls (checked first: their prompt holds a child's transcript).
        "Summarize what the agent did": [calls(("submit", {"answer": "SUMMARY of the child"}))],
        ROOT_TASK: [
            calls(("python", {"code": ROOT_CODE}), text="I will give each list to a child."),
            calls(("submit", {"answer": "3 fruits and 2 vegetables"})),
        ],
        "count fruits": [
            calls(("python", {"code": "print(len(data.split(',')))"}), text="Counting."),
            calls(("submit", {"answer": "3"})),
        ],
        "count vegetables": [
            calls(("python", {"code": "print(len(data.split(',')))"}), text="Counting."),
            calls(("submit", {"answer": "2"})),
        ],
    }


class HcmFlowModule(ScriptedFlowModule):
    """As in production, the react scope and session stay set while the flow runs.

    The harness module sets them only around accepting the input; the production
    module's forward keeps them for the whole flow, and the hcm flow's own agents
    need the session to find their conversation.
    """

    def __call__(self, question: str, session_id: str, **kwargs: Any) -> Any:
        from clio_agent.gact import context

        tokens = [
            context.set_react_scope(self.agent_def.id),
            context.set_react_session(session_id),
        ]
        try:
            return super().__call__(question, session_id, **kwargs)
        finally:
            for token in reversed(tokens):
                context.reset(token)


@pytest.fixture
def hcm_app(
    request: pytest.FixtureRequest, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, Any]]:
    monkeypatch.chdir(tmp_path)
    custom_marketplace(tmp_path, monkeypatch, agents={"hcm_agents.py": AGENTS})
    from clio_agent.gact.agents import builders

    def no_program(**_: Any) -> Any:  # the hcm flow runs its own agents, never ReAct
        raise AssertionError("the hcm flow should not run the agent's ReAct program")

    def build(base_agent: Any, agent_def: Any, resolution: Any = None) -> ScriptedFlowModule:
        return HcmFlowModule(agent_def, resolution, no_program)

    monkeypatch.setattr(builders, "build_agent_module", build)
    # A test may give its own scripts (indirect parametrization); the default otherwise.
    engine = TaskRoutedEngine(getattr(request, "param", None) or _routes())
    lm = dspy.LM(
        MODEL, engine=engine, async_engine=AsyncScriptedEngine(engine), cache=False, num_retries=0
    )
    app = build_app(sessions_path=tmp_path / "sessions.json", agent=FakeHost())
    with dspy.context(lm=lm), TestClient(app) as client:
        yield client, engine


def _tool_results(request: Request) -> str:
    return "\n".join(
        "".join(str(getattr(inner, "text", "")) for inner in getattr(part, "content", ()) or ())
        for message in request.messages
        for part in message.parts
        if type(part).__name__ == "ToolResultPart"
    )


def _run(client: TestClient, agent: str) -> str:
    sid = new_session(client, f"clio/{agent}")
    post(client, sid, PROMPT)
    message = wait_until(lambda: (assistant_messages(client, sid) or [None])[-1], timeout=120)
    return text_of(message)


@pytest.mark.parametrize(
    ("agent", "keys", "extra"),
    [
        ("hcmp1", "['answer', 'history']", "# Agent root/c0"),
        ("hcmp2", "['answer', 'summary']", "'SUMMARY of the '"),
        ("hcmp3", "['answer', 'pointer']", "# Agent root/c0"),
    ],
)
def test_children_run_as_clio_tasks_and_return_by_policy(
    hcm_app: tuple[TestClient, Any], agent: str, keys: str, extra: str
) -> None:
    client, engine = hcm_app
    assert "3 fruits and 2 vegetables" in _run(client, agent)

    # The root's second request carries what its code printed: the children's results.
    root_second = engine.by_route[ROOT_TASK][1]
    printed = _tool_results(root_second)
    assert f"KEYS [{keys}, {keys}]" in printed
    assert "ANSWERS ['3', '2']" in printed
    assert extra in printed

    # Each child ran as its own agent with its own data, and saw only its own task.
    for route in ("count fruits", "count vegetables"):
        first = engine.by_route[route][0]
        assert "`data`: your input" in first.system
        assert "rlm_query" not in first.system  # text children stay on level 1
        assert PROMPT not in TaskRoutedEngine.task_of(first)

    # P2 only: one summary call per child, after the child finished.
    summaries = engine.by_route["Summarize what the agent did"]
    assert len(summaries) == (2 if agent == "hcmp2" else 0)


def test_a_run_without_a_policy_is_refused(hcm_app: tuple[TestClient, Any]) -> None:
    client, engine = hcm_app
    sid = new_session(client, "clio/hcmnopolicy")
    post(client, sid, PROMPT)

    def ended() -> Any:
        rows = client.get(f"/v1/sessions/{sid}/messages").json()["messages"]
        return [m for m in rows if m["role"] == "assistant" and m.get("stop_reason")]

    wait_until(ended, timeout=120)
    assert engine.requests == []  # refused before any model call


def test_a_limit_refuses_new_children_and_the_agent_answers_anyway(
    hcm_app: tuple[TestClient, Any],
) -> None:
    client, engine = hcm_app
    assert "3 fruits and 2 vegetables" in _run(client, "hcmfanout")  # it still answers
    printed = _tool_results(engine.by_route[ROOT_TASK][1])
    assert "refused: this call is over your max_fanout limit" in printed
    assert engine.by_route["count fruits"] == []  # no child was started
    assert engine.by_route["count vegetables"] == []


def _routes_with_two_llm_calls() -> dict[str, list[Reply]]:
    """The fruit child makes two llm_query calls; with max_llm_calls=1 the second is
    refused, so the run reaches its limit before the children's P2 summaries."""
    routes = _routes()
    routes["count fruits"] = [
        calls(
            (
                "python",
                {
                    "code": "a = llm_query('PROMPT-ALPHA count')\n"
                    "b = llm_query('PROMPT-BETA count')\nprint(a, b)"
                },
            )
        ),
        calls(("submit", {"answer": "3"})),
    ]
    routes["PROMPT-ALPHA"] = [calls(("submit", {"answer": "three"}))]
    routes["PROMPT-BETA"] = [calls(("submit", {"answer": "never asked"}))]
    return routes


@pytest.mark.parametrize("hcm_app", [_routes_with_two_llm_calls()], indirect=True)
def test_p2_skips_the_summary_call_once_the_run_reached_a_limit(
    hcm_app: tuple[TestClient, Any],
) -> None:
    client, engine = hcm_app
    assert "3 fruits and 2 vegetables" in _run(client, "hcmp2limited")
    # The first llm_query ran; the second was refused by max_llm_calls.
    assert len(engine.by_route["PROMPT-ALPHA"]) == 1
    assert engine.by_route["PROMPT-BETA"] == []
    fruit_output = _tool_results(engine.by_route["count fruits"][1])
    assert "refused: the run reached its max_llm_calls limit" in fruit_output
    # The fruit child ended after the run reached the limit, so its summary call was not
    # made: the limit refuses every new model call, the summary included, and the parent
    # gets a note instead. (The children run in parallel: the vegetable child may end,
    # and be summarized, before the limit is reached; under load it sometimes does.)
    summaries = engine.by_route["Summarize what the agent did"]
    assert len(summaries) <= 1
    assert all("count vegetables" in TaskRoutedEngine.task_of(r) for r in summaries)
    printed = _tool_results(engine.by_route[ROOT_TASK][1])
    assert "KEYS [['answer', 'summary'], ['answer', 'summary']]" in printed
    assert "EXTRA ['(no summary: th'" in printed  # the fruit child, first in order


def _piece_child(request: Request) -> Reply:
    """A code-split child: print its piece, then answer with what it printed."""
    printed = _tool_results(request)
    if not printed:
        return calls(("python", {"code": "print(repr(data))"}))
    return calls(("submit", {"answer": printed}))


def _routes_for_code_split() -> dict[str, Any]:
    """Code splits the 74-character prompt into 2 pieces of up to 40 characters."""
    return {
        # The one model call that writes the task every piece's child gets.
        "A long text has been split into": [
            calls(("submit", {"answer": "Count the items in your piece."}))
        ],
        # The root, after code split its input: it combines child_results (matched
        # before the children: its task quotes the child task).
        "was split by code": [
            calls(("python", {"code": "print([r['answer'] for r in child_results])"})),
            calls(("submit", {"answer": "3 fruits and 2 vegetables"})),
        ],
        "Count the items in your piece.": _piece_child,
    }


@pytest.mark.parametrize("hcm_app", [_routes_for_code_split()], indirect=True)
def test_code_splits_a_long_text_and_the_root_combines(hcm_app: tuple[TestClient, Any]) -> None:
    client, engine = hcm_app
    assert "3 fruits and 2 vegetables" in _run(client, "hcmcodesplit")
    # One model call wrote the child task; it saw the question and the start of the text.
    (task_request,) = engine.by_route["A long text has been split into"]
    assert "2 consecutive pieces of up to 40 characters" in TaskRoutedEngine.task_of(task_request)
    # Code started one child per piece (two steps each), each with its own piece only.
    assert len(engine.by_route["Count the items in your piece."]) == 4
    # The root combined the results, in piece order whatever order the children
    # finished in, and was not offered rlm_query (text stays on level 1).
    combine = engine.by_route["was split by code"]
    assert "rlm_query" not in combine[0].system
    assert str([repr(PROMPT[:40]), repr(PROMPT[40:])]) in _tool_results(combine[1])


def test_a_later_turn_in_the_same_conversation_does_not_start_hcm_again(
    hcm_app: tuple[TestClient, Any],
) -> None:
    """Seen live: a finished or cancelled child's notice woke the parent conversation,
    and the hcm flow started over with new children. Once per conversation."""
    client, engine = hcm_app
    sid = new_session(client, "clio/hcmp1")
    post(client, sid, PROMPT)
    wait_until(lambda: len(assistant_messages(client, sid)) >= 1, timeout=120)
    from clio_agent.hcm import store

    # The flow marked its run as ended when it finished.
    assert (store.session_record(sid) or {}).get("ended") is True
    before = len(engine.requests)
    post(client, sid, PROMPT)  # a second turn in the same conversation
    replies = wait_until(
        lambda: [m for m in assistant_messages(client, sid) if "already ran HCM run" in text_of(m)],
        timeout=120,
    )
    assert replies  # the second turn answered without running HCM again
    assert len(engine.requests) == before  # no model call, no child


def _routes_for_reuse() -> dict[str, Any]:
    routes = {"Summarize what the agent did": [calls(("submit", {"answer": "SUMMARY"}))]}
    routes.update(_routes_for_code_split())
    routes["was split by code"] = lambda request: (
        calls(("submit", {"answer": "3 fruits and 2 vegetables"}))
    )
    return routes


@pytest.mark.parametrize("hcm_app", [_routes_for_reuse()], indirect=True)
def test_the_child_task_is_written_once_per_question_and_reused_by_every_policy(
    hcm_app: tuple[TestClient, Any],
) -> None:
    """P1, P2 and P3 of one question must differ only in the policy: the second run
    reuses the child task the first one wrote instead of asking a model again."""
    client, engine = hcm_app
    prompt = "Reuse test. " + PROMPT  # its own text: no task saved by another test
    for agent in ("hcmcodesplit", "hcmcodesplitp2"):
        sid = new_session(client, f"clio/{agent}")
        post(client, sid, prompt)
        wait_until(lambda sid=sid: assistant_messages(client, sid), timeout=120)
    # The child task was written by one model call, in the first run only.
    assert len(engine.by_route["A long text has been split into"]) == 1
    # Both runs' children (3 pieces each, two steps each) got that same task.
    child_requests = engine.by_route["Count the items in your piece."]
    assert len(child_requests) == 12
    tasks = {TaskRoutedEngine.task_of(r) for r in child_requests}
    assert tasks == {"Count the items in your piece."}
