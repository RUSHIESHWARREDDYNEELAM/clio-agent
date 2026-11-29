"""One HCM agent run end to end on a scripted model: no network, no tokens.

The scripted model (``tests._scripted_engine``) plays back prepared replies and keeps
every request the agent sends, so these tests check what the model was really sent:
only the HCM instructions, ``python`` and ``submit``, the task and the agent's own
steps, never the input itself.
"""

from __future__ import annotations

from typing import Any

import dspy
import pytest

from clio_agent.hcm.agent import plain_call, run_agent
from tests._scripted_engine import Reply, calls, scripted_lm

pytestmark = pytest.mark.usefixtures("clio_core_plane")

#: A marker that is only in the input: if it ever reaches a request, the input leaked.
MARKER = "ZEBRA-MARKER-7731"


def _text_of(request: Any) -> str:
    """Everything a request carries as text: system, messages and tool names."""
    parts = [str(request.system or "")]
    for message in request.messages:
        for part in message.parts:
            parts.append(str(getattr(part, "text", "") or ""))
            parts.append(str(getattr(part, "input", "") or ""))
            for inner in getattr(part, "content", ()) or ():
                parts.append(str(getattr(inner, "text", "") or ""))
    return "\n".join(parts)


def _functions(path: str, model_calls: list[dict[str, str]], children: list[Any]) -> dict:
    """The sandbox functions as the hcm flow wires them, with ``rlm_query`` faked."""
    queries = iter(range(1000))

    def llm_query(prompt: str) -> str:
        answer, used = plain_call(str(prompt), scope=f"hcm/test/{path}/q{next(queries)}")
        model_calls.append({"model": used, "prompt": str(prompt), "answer": answer})
        return answer

    def rlm_query(task: str, data: Any = None) -> dict:
        children.append((task, data))
        return {"answer": f"child counted {len(str(data))} characters"}

    return {
        "llm_query": llm_query,
        "llm_query_batched": lambda prompts: [llm_query(p) for p in prompts],
        "rlm_query": rlm_query,
        "rlm_query_batched": lambda tasks, datas: [
            rlm_query(t, d) for t, d in zip(tasks, datas, strict=True)
        ],
    }


def test_root_agent_reads_its_input_only_through_code() -> None:
    context = ("lorem ipsum " * 900 + MARKER + " ") * 2  # ~21,700 characters
    script = [
        calls(("python", {"code": "print(len(context))"}), text="My input is not in the prompt."),
        calls(("python", {"code": "print('y' * 9000)"})),
        calls(
            ("python", {"code": "r = llm_query('Is this review positive: great phone'); print(r)"})
        ),
        # the llm_query call above is answered here, inside step 3
        calls(("submit", {"answer": "positive"})),
        calls(("python", {"code": "print(rlm_query('count characters', context[:8000]))"})),
        calls(("submit", {"answer": "done"})),
    ]
    lm, engine = scripted_lm(script)
    model_calls: list[dict[str, str]] = []
    children: list[Any] = []
    with dspy.context(lm=lm):
        run = run_agent(
            scope="hcm/test/root",
            path="root",
            task="Answer the question asked in `context`.",
            input_name="context",
            value=context,
            functions=_functions("root", model_calls, children),
            can_delegate=True,
            max_iters=10,
            model_calls=model_calls,
        )

    assert run.answer == "done"
    outputs = [step["output"] for step in run.steps]
    assert outputs[0] == str(len(context))  # len(context) works on the variable
    assert outputs[1].startswith("y" * 8000) and "output cut at 8000 of 9000" in outputs[1]
    assert outputs[2] == "positive"  # llm_query's answer came back into the sandbox
    assert outputs[3] == "{'answer': 'child counted 8000 characters'}"
    assert children == [("count characters", context[:8000])]

    # The input never reached the model, in any request of the agent or of llm_query.
    # 5 agent steps (4 python, 1 submit) and 1 llm_query call.
    assert len(engine.requests) == 6
    assert all(MARKER not in _text_of(request) for request in engine.requests)

    # The agent's requests: only python and submit, the HCM instructions, the task first.
    agent_requests = [r for r in engine.requests if {t.name for t in r.tools} != {"submit"}]
    assert len(agent_requests) == 5
    for request in agent_requests:
        assert {t.name for t in request.tools} == {"python", "submit"}
        assert "`context`: your input. It is NOT in your prompt" in request.system
        assert "Answer the question asked in `context`." in _text_of(request)
    # No CLIO session notes (workspace paths, plugin list) in the agent's context.
    assert all("Active workspace root" not in _text_of(r) for r in engine.requests)

    # llm_query's request: no sandbox tools, and the prompt the code passed.
    query_request = engine.requests[3]
    assert {t.name for t in query_request.tools} == {"submit"}
    assert "Is this review positive: great phone" in _text_of(query_request)

    # The transcript records every step, the model call made from code and its model.
    transcript = run.transcript()
    assert "## Step 3: model call 1 on scripted/model" in transcript
    assert "Is this review positive: great phone" in transcript
    assert transcript.rstrip().endswith("## Answer\ndone")
    # It is the context window: the task, the model's own text, each code step, output.
    assert "## Task\nAnswer the question asked in `context`." in transcript
    assert "## Model\nMy input is not in the prompt." in transcript
    assert "## Step 1: code\nprint(len(context))" in transcript
    assert f"## Step 1: output\n{len(context)}" in transcript
    assert "## Tool call: submit" in transcript
    assert model_calls == [
        {
            "model": "scripted/model",
            "prompt": "Is this review positive: great phone",
            "answer": "positive",
        }
    ]


def test_child_without_rights_is_not_offered_rlm_query() -> None:
    lm, engine = scripted_lm([calls(("submit", {"answer": "3"}))])
    with dspy.context(lm=lm):
        run = run_agent(
            scope="hcm/test/root/c0",
            path="root/c0",
            task="Count the items in `data`.",
            input_name="data",
            value="a, b, c",
            functions={},
            can_delegate=False,
            max_iters=4,
        )
    assert run.answer == "3"
    system = engine.requests[0].system
    assert "`data`: your input" in system
    assert "rlm_query" not in system and "How to divide" not in system


def test_each_agent_starts_with_a_fresh_context() -> None:
    """Two agents in a row, each in its own scope: the second sees none of the first."""
    lm, engine = scripted_lm(
        [
            calls(("python", {"code": "print('first agent step')"})),
            calls(("submit", {"answer": "one"})),
            Reply(calls=(("submit", {"answer": "two"}),)),
        ]
    )
    with dspy.context(lm=lm):
        for n, path in enumerate(("root/c0", "root/c1")):
            run_agent(
                scope=f"hcm/test/{path}",
                path=path,
                task=f"task {n}",
                input_name="data",
                value="x",
                functions={},
                can_delegate=False,
                max_iters=4,
            )
    second = _text_of(engine.requests[2])
    assert "task 1" in second
    assert "task 0" not in second and "first agent step" not in second


def test_llm_query_recovers_after_replies_without_an_answer() -> None:
    """Two glitched replies (no answer, no submit) used to end the call with no answer;
    with 4 steps the model still ends through the loop with submit."""
    from clio_agent.hcm.agent import PLAIN_CALL_STEPS, plain_call

    assert PLAIN_CALL_STEPS == 4
    glitch = calls(("unknown_tool", {}))  # a step that gives no answer
    lm, engine = scripted_lm([glitch, glitch, calls(("submit", {"answer": "numeric value"}))])
    with dspy.context(lm=lm):
        answer, _ = plain_call("Which label?", scope="hcm/test/root/q0")
    assert answer == "numeric value"
    assert len(engine.requests) == 3
