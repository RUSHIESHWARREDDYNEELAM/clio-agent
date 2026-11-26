"""The ``hcm`` flow: one recursive HCM agent, the root or a child.

The root gets the whole prompt as ``context`` in its sandbox. ``rlm_query(task, data)``
starts a child as a CLIO child task (``ctx.call`` on this same flow), so every child is
ordinary CLIO work: shown in the task view, checkpointed, and under the run's limits.
The child gets ``data`` as its own sandbox variable and returns its answer into the
parent's sandbox as a Python value.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from typing import Any

from clio_agent.hcm import store
from clio_agent.hcm.agent import plain_call, run_agent
from clio_agent.sdk import Flow

#: Marks a child's input, so the flow can tell a child from a root prompt.
CHILD_KEY = "hcm_child"


class HCM(Flow):
    """Recursive agents that keep the input in a Python sandbox and split it over children.

    Options: ``max_iters`` (steps per agent).
    """

    id = "hcm"
    description = (
        "Hierarchical context management: the input stays in a Python sandbox as a "
        "variable, and the agent splits it across child agents it starts from code. "
        "Use for inputs too long to read at once. Options: max_iters."
    )
    shape = """railroad-beta
hcm = sequence(terminal("sandbox: context"), oneOrMore(terminal("child agent")), terminal("answer"));"""
    max_iters: int = 20

    async def forward(self, task: Any, ctx: Any) -> Any:
        spec = _child_spec(task)
        if spec is None:
            # The whole prompt stays in the sandbox; the model's task only points at it.
            path, input_name, value = "root", "context", _as_text(task)
            question = "Answer the question asked in `context`."
        else:
            path, question, input_name, value = spec["path"], spec["task"], "data", spec["data"]
        run_id = str(ctx.run_id)
        loop = asyncio.get_running_loop()
        counter = _Counter()
        store.put("data" if spec else "input", run_id, path, _as_text(value))

        async def start_child(child_task: str, data: Any, child_path: str) -> dict[str, Any]:
            child_input = {CHILD_KEY: 1, "task": child_task, "data": data, "path": child_path}
            result = await ctx.call(type(self), child_input, key=f"hcm:{child_path}", label=child_path)
            return {"answer": _answer(result)}

        def rlm_query(task: str, data: Any = None) -> dict[str, Any]:
            child_path = f"{path}/c{counter.next()}"
            future = asyncio.run_coroutine_threadsafe(start_child(str(task), data, child_path), loop)
            return future.result()

        def rlm_query_batched(tasks: list, datas: list | None = None) -> list:
            datas = list(datas) if datas is not None else [None] * len(tasks)
            return [rlm_query(t, d) for t, d in zip(tasks, datas, strict=True)]

        def llm_query(prompt: str) -> str:
            if not prompt:
                raise ValueError("prompt cannot be empty")
            return plain_call(str(prompt))

        def llm_query_batched(prompts: list) -> list:
            return [llm_query(p) for p in prompts]

        functions = {
            "llm_query": llm_query,
            "llm_query_batched": llm_query_batched,
            "rlm_query": rlm_query,
            "rlm_query_batched": rlm_query_batched,
        }
        context = contextvars.copy_context()
        run = await asyncio.to_thread(
            context.run,
            lambda: run_agent(
                path=path,
                task=question,
                input_name=input_name,
                value=value,
                functions=functions,
                can_delegate=True,
                max_iters=int(self.max_iters),
            ),
        )
        store.put("result", run_id, path, run.answer)
        return {"answer": run.answer, "path": path, "children": counter.value}


class _Counter:
    def __init__(self) -> None:
        self.value = 0
        self._lock = threading.Lock()

    def next(self) -> int:
        with self._lock:
            n = self.value
            self.value += 1
            return n


def _child_spec(task: Any) -> dict[str, Any] | None:
    if isinstance(task, str):
        try:
            task = json.loads(task)
        except (json.JSONDecodeError, ValueError):
            return None
    if isinstance(task, dict) and task.get(CHILD_KEY):
        return task
    return None


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _answer(result: Any) -> str:
    answer = getattr(result, "answer", "")
    if not answer:
        try:
            answer = result["answer"]
        except (KeyError, TypeError):
            answer = getattr(result, "response_text", "")
    return str(answer or "")
