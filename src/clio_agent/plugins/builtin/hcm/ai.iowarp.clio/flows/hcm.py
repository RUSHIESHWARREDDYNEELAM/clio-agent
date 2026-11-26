"""The ``hcm`` flow: one recursive HCM agent, the root or a child.

The root gets the whole prompt as ``context`` in its sandbox. ``rlm_query(task, data)``
stores ``data`` in CLIO Core and starts a child as a CLIO child task (``ctx.call`` on
this same flow) whose input carries only the task and a pointer to that data, so the
data never enters any conversation. The child loads it into its own sandbox as
``data`` and its answer returns into the parent's sandbox as a Python value.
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

    Options: ``max_iters`` (steps per agent) and ``llm_query_model`` (a cheaper model of
    the same account for ``llm_query``; empty uses the run's model).
    """

    id = "hcm"
    description = (
        "Hierarchical context management: the input stays in a Python sandbox as a "
        "variable, and the agent splits it across child agents it starts from code. "
        "Use for inputs too long to read at once. Options: max_iters, llm_query_model."
    )
    shape = """railroad-beta
hcm = sequence(terminal("sandbox: context"), oneOrMore(terminal("child agent")), terminal("answer"));"""
    max_iters: int = 20
    llm_query_model: str = ""

    async def forward(self, task: Any, ctx: Any) -> Any:
        spec = _child_spec(task)
        if spec is None:
            # The root: the whole prompt stays in the sandbox; the task only points at it.
            run_id, path, input_name = str(ctx.run_id), "root", "context"
            value: Any = _as_text(task)
            question = "Answer the question asked in `context`."
            store.put("input", run_id, path, value)
        else:
            run_id, path, input_name = spec["run"], spec["path"], "data"
            value = json.loads(store.load(spec["data_ref"], run_id))
            question = spec["task"]
        loop = asyncio.get_running_loop()
        children = _Counter()
        queries = _Counter()
        model = str(self.llm_query_model or "")
        model_calls: list[dict[str, str]] = []

        async def start_child(child_task: str, data_ref: str, child_path: str) -> dict[str, Any]:
            child_input = {
                CHILD_KEY: 1,
                "run": run_id,
                "path": child_path,
                "task": child_task,
                "data_ref": data_ref,
            }
            result = await ctx.call(
                type(self), child_input, key=f"hcm:{child_path}", label=child_path
            )
            return {"answer": _answer(result)}

        def rlm_query(task: str, data: Any = None) -> dict[str, Any]:
            child_path = f"{path}/c{children.next()}"
            data_ref = store.put("data", run_id, child_path, json.dumps(data, ensure_ascii=False))
            future = asyncio.run_coroutine_threadsafe(
                start_child(str(task), data_ref, child_path), loop
            )
            return future.result()

        def rlm_query_batched(tasks: list, datas: list | None = None) -> list:
            datas = list(datas) if datas is not None else [None] * len(tasks)
            return [rlm_query(t, d) for t, d in zip(tasks, datas, strict=True)]

        def llm_query(prompt: str) -> str:
            if not prompt:
                raise ValueError("prompt cannot be empty")
            scope = f"hcm/{run_id}/{path}/q{queries.next()}"
            answer, used = plain_call(str(prompt), scope=scope, model=model)
            model_calls.append({"model": used, "prompt": str(prompt), "answer": answer})
            return answer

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
                scope=f"hcm/{run_id}/{path}",
                path=path,
                task=question,
                input_name=input_name,
                value=value,
                functions=functions,
                can_delegate=True,
                max_iters=int(self.max_iters),
                model_calls=model_calls,
            ),
        )
        store.put("transcript", run_id, path, run.transcript())
        store.put("result", run_id, path, run.answer)
        return {
            "answer": run.answer,
            "path": path,
            "children": children.value,
            "llm_query_models": sorted({call["model"] for call in model_calls}),
        }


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
