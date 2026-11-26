"""The HCM sandbox: the input stays a variable, host functions are callable, prints are capped."""

from __future__ import annotations

from clio_agent.hcm.sandbox import Sandbox


def test_input_is_a_variable_and_host_functions_return_into_the_sandbox() -> None:
    calls: list[str] = []

    def rlm_query(task: str, data: object = None) -> dict:
        calls.append(task)
        return {"answer": f"{task}:{len(str(data))}"}

    sandbox = Sandbox("context", "x" * 16_000, {"rlm_query": rlm_query})
    try:
        assert sandbox.run_code("print(len(context))") == "16000"
        out = sandbox.run_code(
            "parts = [context[i:i + 8000] for i in range(0, len(context), 8000)]\n"
            "results = [rlm_query('count', p) for p in parts]\n"
            "print(results)"
        )
        assert out == "[{'answer': 'count:8000'}, {'answer': 'count:8000'}]"
        assert calls == ["count", "count"]
    finally:
        sandbox.close()


def test_output_is_cut_at_the_limit_and_errors_name_the_line() -> None:
    steps: list[tuple[str, str]] = []
    sandbox = Sandbox(
        "data", "abc", {}, output_chars=100, on_step=lambda c, o: steps.append((c, o))
    )
    try:
        out = sandbox.run_code("print('y' * 500)")
        assert out.startswith("y" * 100) and "output cut at 100 of 500 characters" in out
        assert "KeyError (line 2)" in sandbox.run_code("a = 1\n{}['missing']")
        assert sandbox.run_code("print(a)") == "1"  # state set before the error is kept
        assert len(steps) == 3
    finally:
        sandbox.close()
