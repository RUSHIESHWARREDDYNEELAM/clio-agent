"""One HCM agent: a ClioReAct loop whose only tools are ``python`` and ``submit``.

Every agent, and every ``llm_query`` call, runs in a context window of its own: its
own ARC react scope, with none of CLIO's turn notes (session facts, plugin list). The
flow runner records the flow's input in the session's main scope, so an agent left in
that scope would see the whole prompt in its context, which is what HCM avoids.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from clio_agent.hcm import split
from clio_agent.hcm.prompts import SUBCALL_INSTRUCTIONS, agent_instructions
from clio_agent.hcm.sandbox import OUTPUT_CHARS, Sandbox


@dataclass
class AgentRun:
    """What one agent did: its instructions, task, every code step and output, and answer."""

    path: str
    task: str
    instructions: str = ""
    #: One entry per ``python`` step: its code, its output, and the model calls its
    #: code made (``llm_query``: model, prompt, answer).
    steps: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""

    def transcript(self) -> str:
        """Everything in the agent's context window, as text (design doc: "A transcript")."""
        lines = [
            f"# Agent {self.path}",
            "",
            "## Instructions",
            self.instructions,
            "",
            "## Task",
            self.task,
        ]
        for n, step in enumerate(self.steps, 1):
            lines += [
                "",
                f"## Step {n}: code",
                step["code"],
                "",
                f"## Step {n}: output",
                step["output"],
            ]
            for k, call in enumerate(step.get("calls", ()), 1):
                lines += [
                    "",
                    f"## Step {n}: model call {k} on {call['model']}",
                    "Prompt:",
                    call["prompt"],
                    "Answer:",
                    call["answer"],
                ]
        lines += ["", "## Answer", self.answer]
        return "\n".join(lines)


@contextmanager
def fresh_context(scope: str) -> Iterator[None]:
    """Run the enclosed ClioReAct in a context window of its own, without turn notes.

    The flow's turn already confirmed its own input, so its ``input_notification_id``
    is set; left set, ClioReAct holds the agent's task back for a confirmation that
    never comes and sends the model no message at all. Clearing it here (and only
    here) makes the agent's task the first message of its own scope.
    """
    from dataclasses import replace  # noqa: PLC0415

    from clio_agent.gact import context as gctx  # noqa: PLC0415

    current = gctx._RUNTIME.get()  # noqa: SLF001 - the turn layer has no token setter
    turn_token = gctx._RUNTIME.set(  # noqa: SLF001
        replace(current, turn=replace(current.turn, input_notification_id=""))
    )
    scope_token = gctx.set_react_scope(scope)
    notes_token = gctx.set_turn_injections(())
    try:
        yield
    finally:
        gctx.reset(notes_token)
        gctx.reset(scope_token)
        gctx.reset(turn_token)


def run_agent(
    *,
    scope: str,
    path: str,
    task: str,
    input_name: str,
    value: Any,
    functions: dict[str, Callable[..., Any]],
    can_delegate: bool,
    max_iters: int = 20,
    output_chars: int = OUTPUT_CHARS,
    model_calls: list[dict[str, str]] | None = None,
    chunk_chars: int = split.CHUNK_CHARS,
) -> AgentRun:
    """Run one agent to its ``submit`` and return what it did.

    ``model_calls`` is the list the agent's ``llm_query`` appends to; each step of the
    transcript gets the calls its code made. ``chunk_chars`` is the text chunk size the
    instructions name (design doc: 8,000).
    """
    import dspy  # noqa: PLC0415

    from clio_agent.gact.agents.clio_react import ClioReAct  # noqa: PLC0415

    instructions = agent_instructions(
        input_name,
        can_delegate=can_delegate,
        output_chars=output_chars,
        kind=split.kind_of(value),
        chunk_chars=chunk_chars,
    )
    run = AgentRun(path=path, task=task, instructions=instructions)
    calls = model_calls if model_calls is not None else []
    seen = 0

    def on_step(code: str, out: str) -> None:
        nonlocal seen
        run.steps.append({"code": code, "output": out, "calls": list(calls[seen:])})
        seen = len(calls)

    sandbox = Sandbox(
        input_name,
        value,
        functions,
        output_chars=output_chars,
        on_step=on_step,
        prelude=split.SANDBOX_HELPERS,
    )
    try:
        signature = dspy.Signature("question -> answer", instructions=instructions)
        tools = [dspy.Tool(sandbox.python_tool(), name="python")]
        with fresh_context(scope):
            run.answer = str(
                ClioReAct(signature, tools=tools, max_iters=max_iters)(question=task).answer
            )
    finally:
        sandbox.close()
    return run


def plain_call(prompt: str, *, scope: str, model: str = "") -> tuple[str, str]:
    """``llm_query``: one model call that sees only ``prompt`` (no tools, no sandbox).

    ``model`` (optional) runs it on another model of the same account, as CLIO's
    summarizer does (``clio_agent.lm.secondary``); empty uses the run's model.
    Returns the answer and the model that gave it.
    """
    import dspy  # noqa: PLC0415

    from clio_agent.gact.agents.clio_react import ClioReAct  # noqa: PLC0415

    signature = dspy.Signature("question -> answer", instructions=SUBCALL_INSTRUCTIONS)
    with fresh_context(scope), _model(model):
        used = str(getattr(dspy.settings.lm, "model", "") or "")
        answer = str(ClioReAct(signature, tools=[], max_iters=2)(question=prompt).answer)
    return answer, used


@contextmanager
def _model(model: str) -> Iterator[None]:
    if not model:
        yield
        return
    import dspy  # noqa: PLC0415

    from clio_agent.lm.secondary import SecondarySettings, resolve_secondary_lm  # noqa: PLC0415

    secondary = resolve_secondary_lm(
        "summarizer", caller_lm=dspy.settings.lm, settings=SecondarySettings(model=model)
    )
    with dspy.context(lm=secondary.lm, adapter=secondary.adapter or dspy.settings.adapter):
        yield
