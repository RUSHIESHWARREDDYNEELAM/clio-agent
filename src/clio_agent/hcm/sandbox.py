"""One agent's Python sandbox: its input variable, its host functions, its print cap.

The input (``context`` for the root, ``data`` for a child) is injected once and lives
only in the sandbox, so it reaches the model only as far as the model's own code
prints it. The sandbox is DSPy's ``PythonInterpreter`` (Deno + Pyodide: no host
filesystem or network). It must be driven from one thread, while ClioReAct may run a
tool call on another, so each sandbox owns a one-thread executor.
"""

from __future__ import annotations

import contextvars
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

#: The most characters one ``python`` call returns to the model (design doc: 8,000).
OUTPUT_CHARS = 8_000

#: Runs the model's code so any exception reaches the host as plain text with its line
#: number; variables set before the error are kept.
_GUARD = """
try:
    exec(compile(_hcm_code, "<repl>", "exec"), globals())
except Exception as _hcm_e:
    import traceback as _hcm_tb
    _hcm_ln = [f.lineno for f in _hcm_tb.extract_tb(_hcm_e.__traceback__) if f.filename == "<repl>"]
    raise RuntimeError(type(_hcm_e).__name__ + (" (line %d)" % _hcm_ln[-1] if _hcm_ln else "") + ": " + str(_hcm_e)) from None
"""


class Sandbox:
    """A persistent Python REPL holding one input variable and the given host functions."""

    def __init__(
        self,
        input_name: str,
        value: Any,
        functions: dict[str, Callable[..., Any]],
        *,
        output_chars: int = OUTPUT_CHARS,
        on_step: Callable[[str, str], None] | None = None,
        prelude: str = "",
        extra: dict[str, Any] | None = None,
    ) -> None:
        self.input_name = input_name
        self._value = value
        #: More variables set next to the input (e.g. ``child_results`` for a root that
        #: combines what code-split children returned).
        self._extra = dict(extra or {})
        self._functions = dict(functions)
        self.output_chars = output_chars
        self._on_step = on_step
        #: Code run once at start (and after a restart) before the model's first step,
        #: such as the input-splitting helpers of :mod:`clio_agent.hcm.split`.
        self._prelude = prelude
        self.restarts = 0
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"hcm-repl-{input_name}")
        self._start()

    def _start(self) -> None:
        from dspy.primitives.python_interpreter import PythonInterpreter  # noqa: PLC0415

        self._interp = PythonInterpreter(tools=self._functions)
        self._run("", {self.input_name: self._value, **self._extra})
        if self._prelude:
            self._run(self._prelude)

    def _run(self, code: str, variables: dict[str, Any] | None = None) -> Any:
        context = contextvars.copy_context()
        return self._exec.submit(context.run, self._interp.execute, code, variables).result()

    def restart(self) -> None:
        """A crashed sandbox loses its state: start a fresh one with the input restored."""
        self.restarts += 1
        try:
            self._exec.submit(self._interp.shutdown).result()
        except Exception:  # noqa: BLE001 - the old process is already broken
            pass
        self._start()

    def close(self) -> None:
        try:
            self._exec.submit(self._interp.shutdown).result()
        finally:
            self._exec.shutdown(wait=True)

    def run_code(self, code: str) -> str:
        """Run ``code`` and return what it printed, cut at ``output_chars``."""
        from dspy.primitives.code_interpreter import (  # noqa: PLC0415
            CodeExecutionError,
            CodeInterpreterError,
        )

        syntax = _syntax_detail(code)
        try:
            if syntax:
                raise SyntaxError(syntax)
            result = self._run(_GUARD, {"_hcm_code": code})
        except SyntaxError as exc:
            out = f"[Error] {exc}"
        except CodeExecutionError as exc:
            out = f"[Error] {_guarded_message(str(exc))}"
        except CodeInterpreterError as exc:
            self.restart()
            out = (
                f"[Error] The sandbox crashed ({exc}) and was restarted. `{self.input_name}` "
                "is loaded again; every other variable you created is gone."
            )
        else:
            out = "\n".join(map(str, result)) if isinstance(result, list) else str(result or "")
            out = out.rstrip("\n") or "(no output - did you forget to print?)"
        if len(out) > self.output_chars:
            out = out[: self.output_chars] + (
                f"\n... [output cut at {self.output_chars} of {len(out)} characters]"
            )
        if self._on_step is not None:
            self._on_step(code, out)
        return out

    def python_tool(self) -> Callable[[str], str]:
        sandbox = self

        def python(code: str) -> str:
            """Run Python code in your persistent sandbox and return what it printed."""
            return sandbox.run_code(code)

        return python


def _guarded_message(message: str) -> str:
    """'RuntimeError: ["KeyError (line 2): ..."]' -> 'KeyError (line 2): ...'."""
    prefix = "RuntimeError: "
    if message.startswith(prefix):
        try:
            args = json.loads(message[len(prefix) :].replace("['", '["').replace("']", '"]'))
            if isinstance(args, list) and len(args) == 1:
                return str(args[0])
        except json.JSONDecodeError:
            return message[len(prefix) :].strip("[]'\"")
    return message


def _syntax_detail(code: str) -> str:
    """Pyodide's syntax errors reach the host with an empty message: compile on the
    host instead, which names the line and shows it."""
    try:
        compile(code, "<repl>", "exec")
    except SyntaxError as exc:
        line = (exc.text or "").rstrip()
        return f"SyntaxError: {exc.msg} (line {exc.lineno}): {line}"
    return ""
