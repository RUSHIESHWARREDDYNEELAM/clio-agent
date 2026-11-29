"""One HCM agent: a ClioReAct loop whose only tools are ``python`` and ``submit``.

Every agent, and every ``llm_query`` call, runs in a context window of its own: its
own ARC react scope, with none of CLIO's turn notes (session facts, plugin list). The
flow runner records the flow's input in the session's main scope, so an agent left in
that scope would see the whole prompt in its context, which is what HCM avoids.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from clio_agent.hcm import split
from clio_agent.hcm.prompts import SUBCALL_INSTRUCTIONS, agent_instructions
from clio_agent.hcm.sandbox import OUTPUT_CHARS, Sandbox
from clio_agent.hcm.transcript import AgentRun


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
    policy: str = "",
    extra: dict[str, Any] | None = None,
    preface: str = "",
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    max_tokens: int = 0,
    timeout_s: float = 0,
) -> AgentRun:
    """Run one agent to its ``submit`` and return what it did.

    ``model_calls`` is the list the agent's ``llm_query`` appends to; each step of the
    transcript gets the calls its code made. ``chunk_chars`` is the text chunk size the
    instructions name (design doc: 8,000); ``policy`` says what comes back with each
    child's answer (:mod:`clio_agent.hcm.policies`). ``on_progress`` is told after
    every step (its number, code and output), so an agent that never reaches ``submit``
    still leaves its latest work behind. ``max_tokens`` and ``timeout_s`` cap each of
    the agent's own model calls (0: none).
    """
    import dspy  # noqa: PLC0415

    from clio_agent.gact.agents.clio_react import ClioReAct  # noqa: PLC0415

    instructions = agent_instructions(
        input_name,
        can_delegate=can_delegate,
        output_chars=output_chars,
        kind=split.kind_of(value),
        chunk_chars=chunk_chars,
        policy=policy,
    )
    run = AgentRun(path=path, task=task, instructions=instructions, preface=preface)
    calls = model_calls if model_calls is not None else []
    seen = 0

    def on_step(code: str, out: str) -> None:
        nonlocal seen
        run.steps.append({"code": code, "output": out, "calls": list(calls[seen:])})
        seen = len(calls)
        if on_progress is not None:
            on_progress({"step": len(run.steps), "code": code, "output": out})

    sandbox = Sandbox(
        input_name,
        value,
        functions,
        output_chars=output_chars,
        on_step=on_step,
        prelude=split.SANDBOX_HELPERS,
        extra=extra,
    )
    try:
        signature = dspy.Signature("question -> answer", instructions=instructions)
        tools = [dspy.Tool(sandbox.python_tool(), name="python")]
        with fresh_context(scope), _model("", max_tokens, timeout_s):
            prediction = ClioReAct(signature, tools=tools, max_iters=max_iters)(question=task)
            # A reply with no tool call ends a ClioReAct turn as the answer. When that
            # reply is a tool call written as text, the agent gets one more turn in the
            # same scope (its history and sandbox kept) with a note saying so.
            for _ in range(MARKUP_RETRIES):
                if not is_tool_markup(str(prediction.answer)):
                    break
                prediction = ClioReAct(signature, tools=tools, max_iters=max_iters)(
                    question=MARKUP_NOTE
                )
        run.answer = str(prediction.answer)
        # The agent's context window as CLIO holds it: the transcript is rendered from it.
        run.messages = tuple(getattr(prediction, "messages", None) or ())
        if is_tool_markup(run.answer):
            raise NotAnAnswer(
                f"the agent's answer was a tool call written as text on {MARKUP_RETRIES + 1} "
                f"turns: {run.answer.strip()[:200]!r}"
            )
    finally:
        sandbox.close()
    return run


#: Steps one ``llm_query`` call may take. Seen on OOLONG (Haiku): a reply that was only
#: line breaks or one repeated word (CLIO flags it "formatting_only_repetition") used
#: a step without an answer; with 2 steps, two such replies ended the call with no
#: answer. 4 steps leave room to recover and still end through the loop (submit).
PLAIN_CALL_STEPS = 4


#: Defaults for ``llm_query`` calls (decided 2026-11-26, after the RLM repo): a reply cap
#: and a time limit per call. Seen on OOLONG (Haiku): about 1 call in 85 fell into a
#: repetition loop and ran to the model's own output limit (one wrote 269,832
#: characters in almost 5 minutes; another spent 7 minutes and 128,211 tokens before it
#: answered). The cap ends such a reply within seconds; the time limit ends a call that
#: hangs. 0 turns either off.
LLM_QUERY_MAX_TOKENS = 4096
CALL_TIMEOUT_S = 300.0
#: Reply cap of an agent's own steps (2026-11-26; the RLM repo's 32,768-token default):
#: a step writes code, so it gets far more room than an ``llm_query`` reply. Seen on
#: OOLONG: a child's own step went silent for 12 minutes, and CLIO's stall handling
#: retries a silent call with longer and longer waits and never fails it.
AGENT_MAX_TOKENS = 32768
#: Tries one model call gets before its time limit fails it: a call that runs out of
#: time is sent once more (a stall is often one bad connection), then fails.
CALL_TRIES = 2


class CallTimeout(TimeoutError):
    """A model call ran past its time limit on every try."""


def plain_call(
    prompt: str,
    *,
    scope: str,
    model: str = "",
    max_tokens: int = 0,
    timeout_s: float = 0,
) -> tuple[str, str]:
    """``llm_query``: one model call that sees only ``prompt`` (no tools, no sandbox).

    ``model`` (optional) runs it on another model of the same account, as CLIO's
    summarizer does (``clio_agent.lm.secondary``); empty uses the run's model.
    ``max_tokens`` caps each reply (0: the model's own limit); ``timeout_s`` limits
    each model call (0: no limit; see :func:`_with_time_limit`).
    Returns the answer and the model that gave it.
    """
    import dspy  # noqa: PLC0415

    from clio_agent.gact.agents.clio_react import ClioReAct  # noqa: PLC0415

    signature = dspy.Signature("question -> answer", instructions=SUBCALL_INSTRUCTIONS)
    with fresh_context(scope), _model(model, max_tokens, timeout_s):
        used = str(getattr(dspy.settings.lm, "model", "") or "")
        prediction = ClioReAct(signature, tools=[], max_iters=PLAIN_CALL_STEPS)(question=prompt)
        answer = unwrapped_answer(str(prediction.answer))
    return answer, used


#: Seen on OOLONG (Haiku, 2026-11-28, q25 P1): an agent's last reply was only
#: ``<invoke_tool></invoke_tool>`` (a child's: a sentence, then ``<invoke_me>`` tags),
#: a tool call written as text. No tool ran, and ClioReAct took the text as the answer.
#: The tag need not be closed: the 50-question run (2026-11-29) also had ``<invoke:python``
#: followed by code, and a reply cut off at ``<invoke^C``. Only ``<parameter`` needs its
#: ``>``, being a word that could start ordinary text.
_TOOL_TAG = re.compile(
    r"</?\s*(?:invoke[\w-]*|function_calls|function_call|tool_call|tool_use|antml:[\w-]+)"
    r"(?![\w-])|</?\s*parameter\b[^>]*>",
    re.IGNORECASE,
)
MARKUP_RETRIES = 1
MARKUP_NOTE = (
    "Your last reply was a tool call written as text, so no tool ran and it is not an "
    "answer. To run code, call the python tool. To finish, call the submit tool with "
    "your final answer."
)


class NotAnAnswer(RuntimeError):
    """An agent's final reply was a tool call written as text, on every turn it had."""


def is_tool_markup(text: str) -> bool:
    """Whether a reply holds a tool call written as text (a tag such as ``<invoke…>``)."""
    return bool(_TOOL_TAG.search(str(text)))


def unwrapped_answer(text: str) -> str:
    """The answer without a ``submit`` call written around it as text.

    Seen live: the call that writes the child task returned
    ``::submit{"answer": "You are given one piece...", ...}``: the model's submit call
    as text, so every child got its task inside that wrapper.
    """
    import json  # noqa: PLC0415

    stripped = text.strip()
    for prefix in ("::submit", "submit"):
        if stripped.startswith(prefix + "{"):
            try:
                value = json.loads(stripped[len(prefix) :])
            except ValueError:
                return text
            if isinstance(value, dict) and isinstance(value.get("answer"), str):
                return value["answer"]
    return text


_capped_lms: dict[tuple[str, int], tuple[Any, Any]] = {}
_capped_lock = threading.Lock()


@contextmanager
def _model(model: str, max_tokens: int = 0, timeout_s: float = 0) -> Iterator[None]:
    """The model the enclosed calls use: another model of the account (``model``), with
    a reply cap (``max_tokens``) and a time limit per call (``timeout_s``); 0 or "" keeps
    the run's own."""
    if not model and not max_tokens and not timeout_s:
        yield
        return
    import dspy  # noqa: PLC0415

    lm, adapter = dspy.settings.lm, dspy.settings.adapter
    if model:
        from clio_agent.lm.secondary import (  # noqa: PLC0415
            SecondarySettings,
            resolve_secondary_lm,
        )

        secondary = resolve_secondary_lm(
            "summarizer", caller_lm=lm, settings=SecondarySettings(model=model)
        )
        lm, adapter = secondary.lm, secondary.adapter or adapter
    if max_tokens:
        lm, adapter = _with_output_cap(lm, adapter, int(max_tokens))
    if timeout_s and timeout_s > 0:
        lm = _with_time_limit(lm, float(timeout_s))
    with dspy.context(lm=lm, adapter=adapter):
        yield


def _with_time_limit(lm: Any, timeout_s: float, tries: int = CALL_TRIES) -> Any:
    """A copy of ``lm`` whose every call is cancelled after ``timeout_s`` seconds.

    ClioReAct sends each step through ``lm.acall``; the copy runs it under a deadline,
    so the call itself is cancelled (its Claude Code stream with it), not left running.
    A call that runs out of time is sent again up to ``tries`` times in all, then fails
    with :class:`CallTimeout`.
    """
    import copy  # noqa: PLC0415

    import anyio  # noqa: PLC0415

    inner = lm.acall
    timed = copy.copy(lm)

    async def acall(*args: Any, **kwargs: Any) -> Any:
        for _ in range(max(1, tries)):
            with anyio.move_on_after(timeout_s) as deadline:
                return await inner(*args, **kwargs)
            if not deadline.cancelled_caught:
                break
        raise CallTimeout(
            f"the model call took longer than {timeout_s:g} s on each of {max(1, tries)} tries"
        )

    timed.acall = acall
    return timed


def _with_output_cap(lm: Any, adapter: Any, max_tokens: int) -> tuple[Any, Any]:
    """The same model with a reply cap of ``max_tokens``: CLIO builds it from the LM's
    config with ``max_tokens`` set (for Claude Code the cap is part of the process key,
    so capped calls get processes of their own). An LM CLIO did not build (tests) is
    used as it is."""
    from dataclasses import replace  # noqa: PLC0415

    config = getattr(lm, "_clio_provider_config", None)
    if config is None:
        return lm, adapter
    key = (f"{config.provider_id or config.provider}/{config.model}", max_tokens)
    with _capped_lock:
        if key not in _capped_lms:
            from clio_agent.config import create_chat_adapter  # noqa: PLC0415
            from clio_agent.lm.hooked_lm import create_hooked_lm  # noqa: PLC0415

            capped = replace(config, max_tokens=max_tokens)
            _capped_lms[key] = (create_hooked_lm(capped), create_chat_adapter(capped))
        return _capped_lms[key]
