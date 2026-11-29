"""An agent's transcript (design doc: "A transcript is everything in an agent's context
window: its instructions, its task, the code it wrote and the outputs it saw").

It is rendered from the agent's context window as CLIO itself holds it (the
``messages`` ClioReAct returns for the agent's scope), so it has exactly what the model
saw and said: its task, the model's own text and thinking between steps, every tool
call (the code it ran, its ``submit``) and every output. Two things the context window
does not hold are added where they happened: the instructions (the system message),
and the model calls the agent's code made with ``llm_query`` (with the model that
answered), after the output of the ``python`` step that made them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentRun:
    """What one agent did: its instructions, task, context window, code steps and answer."""

    path: str
    task: str
    instructions: str = ""
    #: One entry per ``python`` step, in order: its code, its output, and the model
    #: calls its code made (``llm_query``: model, prompt, answer).
    steps: list[dict[str, Any]] = field(default_factory=list)
    #: The agent's context window as CLIO holds it (ClioReAct's ``messages``).
    messages: Sequence[Any] = ()
    answer: str = ""
    #: What happened before the agent's own steps (e.g. how code split its input).
    preface: str = ""

    def transcript(self) -> str:
        return render(self)


def render(run: AgentRun) -> str:
    lines = [f"# Agent {run.path}", "", "## Instructions", run.instructions]
    if run.preface:
        lines += ["", run.preface]
    if run.messages:
        lines += _from_messages(run)
    else:  # no context window recorded: the steps alone
        lines += ["", "## Task", run.task]
        for n, step in enumerate(run.steps, 1):
            lines += _code_step(n, step["code"], step["output"], step.get("calls", ()))
    lines += ["", "## Answer", run.answer]
    return "\n".join(lines)


def _from_messages(run: AgentRun) -> list[str]:
    lines: list[str] = []
    python_steps = iter(run.steps)
    pending: dict[str, str] = {}  # call id -> tool name, to tell python results apart
    n = 0
    for message in run.messages:
        role = str(getattr(message, "role", ""))
        for part in getattr(message, "parts", ()) or ():
            kind = type(part).__name__
            if role == "user" and kind == "TextPart":
                lines += ["", "## Task", str(part.text)]
            elif kind == "ThinkingPart":
                text = str(getattr(part, "text", "") or getattr(part, "thinking", "") or "")
                if text:
                    lines += ["", "## Model thinking", text]
            elif kind == "TextPart" and str(part.text).strip():
                lines += ["", "## Model", str(part.text)]
            elif kind == "ToolCallPart":
                name = str(getattr(part, "name", ""))
                pending[str(getattr(part, "id", ""))] = name
                args = dict(getattr(part, "input", {}) or {})
                if name == "python":
                    n += 1
                    lines += ["", f"## Step {n}: code", str(args.get("code", ""))]
                else:
                    lines += ["", f"## Tool call: {name}", _args(args)]
            elif kind == "ToolResultPart":
                name = pending.get(str(getattr(part, "id", "")), "") or str(
                    getattr(part, "name", "") or ""
                )
                text = "".join(
                    str(getattr(p, "text", "")) for p in getattr(part, "content", ()) or ()
                )
                if name == "python":
                    step = next(python_steps, None)
                    lines += ["", f"## Step {n}: output", text]
                    if step is not None:
                        lines += _calls(n, step.get("calls", ()))
                else:
                    lines += ["", f"## Tool result: {name or 'tool'}", text]
    return lines


def _code_step(n: int, code: str, output: str, calls: Sequence[dict[str, str]]) -> list[str]:
    return ["", f"## Step {n}: code", code, "", f"## Step {n}: output", output, *_calls(n, calls)]


def _calls(n: int, calls: Sequence[dict[str, str]]) -> list[str]:
    lines: list[str] = []
    for k, call in enumerate(calls, 1):
        lines += [
            "",
            f"## Step {n}: model call {k} on {call['model']}",
            "Prompt:",
            call["prompt"],
            "Answer:",
            call["answer"],
        ]
    return lines


def _args(args: dict[str, Any]) -> str:
    return "\n".join(f"{key}: {value}" for key, value in args.items())
