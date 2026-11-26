"""One HCM agent: a ClioReAct loop whose only tools are ``python`` and ``submit``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from clio_agent.hcm.prompts import SUBCALL_INSTRUCTIONS, agent_instructions
from clio_agent.hcm.sandbox import OUTPUT_CHARS, Sandbox


@dataclass
class AgentRun:
    """What one agent did: its task, every code step and output, and its answer."""

    path: str
    task: str
    instructions: str = ""
    steps: list[dict[str, str]] = field(default_factory=list)
    answer: str = ""


def run_agent(
    *,
    path: str,
    task: str,
    input_name: str,
    value: Any,
    functions: dict[str, Callable[..., Any]],
    can_delegate: bool,
    max_iters: int = 20,
    output_chars: int = OUTPUT_CHARS,
) -> AgentRun:
    """Run one agent to its ``submit`` and return what it did."""
    import dspy  # noqa: PLC0415

    from clio_agent.gact.agents.clio_react import ClioReAct  # noqa: PLC0415

    instructions = agent_instructions(input_name, can_delegate=can_delegate, output_chars=output_chars)
    run = AgentRun(path=path, task=task, instructions=instructions)

    def on_step(code: str, out: str) -> None:
        run.steps.append({"code": code, "output": out})

    sandbox = Sandbox(input_name, value, functions, output_chars=output_chars, on_step=on_step)
    try:
        signature = dspy.Signature("question -> answer", instructions=instructions)
        agent = ClioReAct(signature, tools=[dspy.Tool(sandbox.python_tool(), name="python")], max_iters=max_iters)
        run.answer = str(agent(question=task).answer)
    finally:
        sandbox.close()
    return run


def plain_call(prompt: str) -> str:
    """``llm_query``: one model call that sees only ``prompt`` (no tools, no sandbox)."""
    import dspy  # noqa: PLC0415

    from clio_agent.gact.agents.clio_react import ClioReAct  # noqa: PLC0415

    signature = dspy.Signature("question -> answer", instructions=SUBCALL_INSTRUCTIONS)
    return str(ClioReAct(signature, tools=[], max_iters=2)(question=prompt).answer)
