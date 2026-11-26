"""The whole ``hcm`` flow on CLIO's real task layer, on a scripted model: no tokens.

CLIO's flow test harness (``tests.test_flows.conftest``) runs flows on the real task
layer, so ``rlm_query`` starts real CLIO child tasks and the records go to CLIO Core.
The model is scripted per agent: each agent's replies are chosen by its task (the first
message of its own context), so the root, each child and each P2 summary call get their
own script whatever order they run in.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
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

    def __init__(self, routes: dict[str, Sequence[Reply]]) -> None:
        super().__init__([])
        self.routes = {key: list(script) for key, script in routes.items()}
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
        reply = script[index % len(script)] if route.startswith("Summarize") else script[index]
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
    # No summary call was made: the limit refuses every new model call, the summary
    # included, and the parent gets a note instead of a summary.
    assert engine.by_route["Summarize what the agent did"] == []
    printed = _tool_results(engine.by_route[ROOT_TASK][1])
    assert "KEYS [['answer', 'summary'], ['answer', 'summary']]" in printed
    assert "'(no summary: th'" in printed
