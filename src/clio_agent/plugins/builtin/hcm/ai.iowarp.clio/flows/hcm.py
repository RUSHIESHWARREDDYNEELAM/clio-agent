"""The ``hcm`` flow: one recursive HCM agent, the root or a child.

The root gets the whole prompt as ``context`` in its sandbox. ``rlm_query(task, data)``
stores ``data`` in CLIO Core and starts a child as a CLIO child task (``ctx.call`` on
this same flow) whose input carries only the task, a pointer to that data and the run's
options, so the data never enters any conversation and every child runs under the same
options as the root. The child loads its data into its own sandbox as ``data``; when it
finishes, its answer returns into the parent's sandbox as a Python value, together with
what the run's context policy adds (:mod:`clio_agent.hcm.policies`).
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from typing import Any

from clio_agent.hcm import limits, policies, split, store
from clio_agent.hcm.agent import plain_call, run_agent
from clio_agent.sdk import Flow

#: Marks a child's input, so the flow can tell a child from a root prompt.
CHILD_KEY = "hcm_child"

#: The options a run passes down to every child (``ctx.call`` on the flow class would
#: otherwise start each child on the flow's defaults).
RUN_OPTIONS = (
    "max_iters",
    "chunk_chars",
    "llm_query_model",
    "policy",
    "summary_model",
    "ask_more_usd",
    *limits.DEFAULTS,
)


class HCM(Flow):
    """Recursive agents that keep the input in a Python sandbox and split it over children.

    Options: ``policy`` (required: what a child sends back with its answer, P1 full
    history, P2 summary or P3 pointer into CLIO Core), ``max_iters`` (steps per agent), ``chunk_chars``
    (text chunk size, 8,000), ``llm_query_model`` and ``summary_model`` (another model of
    the same account for ``llm_query`` and for P2's summaries; empty uses the run's model).
    """

    id = "hcm"
    description = (
        "Hierarchical context management: the input stays in a Python sandbox as a "
        "variable, and the agent splits it across child agents it starts from code. "
        "Use for inputs too long to read at once. Options: policy (required: P1, P2 or P3), "
        "max_iters, chunk_chars, llm_query_model, summary_model."
    )
    shape = """railroad-beta
hcm = sequence(terminal("sandbox: context"), oneOrMore(terminal("child agent")), terminal("answer"));"""
    #: Required, no default: every run states P1, P2 or P3 (decided 2026-11-25).
    policy: str = ""
    max_iters: int = 20
    #: Characters per text chunk (design doc: 8,000); smaller only for tests.
    chunk_chars: int = split.CHUNK_CHARS
    llm_query_model: str = ""
    summary_model: str = ""
    #: Run limits (design doc: every limit defaults to 0, unlimited, and can be set).
    max_depth: int = 0
    max_wallclock_s: float = 0
    max_tokens: int = 0
    max_usd: float = 0
    max_llm_calls: int = 0
    max_children: int = 0
    max_fanout: int = 0
    #: When max_usd is reached, ask the person whether to add $10 or $5 (a run nobody
    #: watches, such as the OOLONG runner, sets it False and stops at the limit).
    ask_more_usd: bool = True

    def limits(self) -> dict[str, int]:
        """CLIO's own flow limits for this flow, without ``max_depth``.

        CLIO flows read a ``max_depth`` option of their own and count the root flow as
        depth 1, so ``max_depth=1`` would refuse the root's children. HCM's ``max_depth``
        counts levels of children below the root (design doc) and is checked by
        :mod:`clio_agent.hcm.limits`, so CLIO is not asked to check it as well.
        """
        flow_limits = super().limits()
        flow_limits["max_depth"] = 0
        return flow_limits

    async def forward(self, task: Any, ctx: Any) -> Any:
        spec = _child_spec(task)
        if spec is None:
            # The root: the whole prompt stays in the sandbox; the task only points at it.
            options = {name: getattr(self, name) for name in RUN_OPTIONS}
            run_id, path, input_name = str(ctx.run_id), "root", "context"
            root_session = _active_session()
            text = _as_text(task)
            store.put("input", run_id, path, text)
            # A tree or graph given as JSON becomes that object; anything else stays text.
            value: Any = split.parse_root_input(text)
            question = "Answer the question asked in `context`."
            can_delegate = True
        else:
            options = {name: getattr(self, name) for name in RUN_OPTIONS}
            options.update(spec.get("options") or {})
            run_id, path, input_name = spec["run"], spec["path"], "data"
            root_session = str(spec.get("root_session") or "")
            value = json.loads(store.load(spec["data_ref"], run_id))
            question = spec["task"]
            # Text children and graph nodes stay where they are; a tree node goes on
            # down unless it is a leaf (design doc: "When recursion stops").
            can_delegate = split.may_create_children(value)
        policy = policies.checked(options["policy"])
        options["policy"] = policy
        run_limits = limits.checked(options)
        state = limits.run_state(run_id, max_usd=run_limits["max_usd"])
        limits.register_live_calls(state, _active_session())
        rules = split.ChildRules(value)
        loop = asyncio.get_running_loop()
        children = _Counter()
        queries = _Counter()
        model_calls: list[dict[str, str]] = []
        asked = _Counter()

        def spend() -> tuple[int, float]:
            return limits.run_spend(root_session, state.live)

        def ask_more(usd: float, limit: float) -> float:
            question = (
                f"This HCM run has spent {limits.money(usd)}, reaching its limit of "
                f"{limits.money(limit)}. "
                "Add more budget to continue?"
            )
            future = asyncio.run_coroutine_threadsafe(
                ctx.ask(
                    question,
                    options=limits.ASK_OPTIONS,
                    reason="the run reached its hidden budget",
                    key=f"hcm-budget:{path}:{asked.next()}",
                ),
                loop,
            )
            return limits.more_usd_from_answer(future.result())

        guard = limits.Limits(
            run_limits,
            state,
            depth=path.count("/"),
            spend=spend,
            ask=ask_more if bool(options.get("ask_more_usd", True)) else None,
            next_call_usd=lambda: limits.largest_call_usd(state.live),
        )

        async def start_child(child_task: str, data_ref: str, child_path: str) -> dict[str, Any]:
            child_input = {
                CHILD_KEY: 1,
                "run": run_id,
                "path": child_path,
                "task": child_task,
                "data_ref": data_ref,
                "options": options,
                "root_session": root_session,
            }
            result = await ctx.call(
                type(self), child_input, key=f"hcm:{child_path}", label=child_path
            )
            # Every policy carries the answer; the policy decides what comes with it.
            returned = policies.returned_with_answer(policy, run_id, child_path)
            return {"answer": _answer(result), **returned}

        def start_one(task: str, data: Any) -> dict[str, Any]:
            rules.check(data)  # shrink rule; no graph node twice
            child_path = f"{path}/c{children.next()}"
            data_ref = store.put("data", run_id, child_path, json.dumps(data, ensure_ascii=False))
            future = asyncio.run_coroutine_threadsafe(
                start_child(str(task), data_ref, child_path), loop
            )
            return future.result()

        def rlm_query(task: str, data: Any = None) -> dict[str, Any]:
            if not can_delegate:
                raise ValueError("this agent does not create children; answer from your own data")
            guard.before_children(1)
            return start_one(task, data)

        def rlm_query_batched(tasks: list, datas: list | None = None) -> list:
            if not can_delegate:
                raise ValueError("this agent does not create children; answer from your own data")
            datas = list(datas) if datas is not None else [None] * len(tasks)
            if len(datas) != len(tasks):
                raise ValueError("tasks and datas must have the same length")
            guard.before_children(len(tasks))
            return [start_one(t, d) for t, d in zip(tasks, datas, strict=True)]

        def llm_query(prompt: str) -> str:
            if not prompt:
                raise ValueError("prompt cannot be empty")
            guard.before_llm_call()
            scope = f"hcm/{run_id}/{path}/q{queries.next()}"
            answer, used = plain_call(
                str(prompt), scope=scope, model=str(options["llm_query_model"] or "")
            )
            model_calls.append({"model": used, "prompt": str(prompt), "answer": answer})
            return answer

        def llm_query_batched(prompts: list) -> list:
            # A limit reached partway keeps the answers already given; each refused
            # prompt gets the refusal text in its place.
            answers: list[str] = []
            for prompt in prompts:
                try:
                    answers.append(llm_query(prompt))
                except limits.LimitReached as refused:
                    answers.append(f"[{refused}]")
            return answers

        def load(pointer: str) -> str:
            """P3: read one stored item of this run in full from CLIO Core."""
            return store.load(str(pointer), run_id)

        functions = {
            "llm_query": llm_query,
            "llm_query_batched": llm_query_batched,
            "rlm_query": rlm_query,
            "rlm_query_batched": rlm_query_batched,
        }
        if policy == policies.P3:
            functions["load"] = load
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
                can_delegate=can_delegate,
                max_iters=int(options["max_iters"]),
                model_calls=model_calls,
                chunk_chars=int(options["chunk_chars"]),
                policy=policy,
            ),
        )
        transcript = run.transcript()
        store.put("transcript", run_id, path, transcript)
        store.put("result", run_id, path, run.answer)
        summary_model = ""
        if spec is not None and policy == policies.P2 and guard.stopped():
            # A reached limit refuses new model calls, the summary call included.
            store.put("summary", run_id, path, "(no summary: the run reached its limit)")
        elif spec is not None and policy == policies.P2:
            # P2: the child's summary is a separate model call, maybe on a cheaper model.
            summary, summary_model = await asyncio.to_thread(
                contextvars.copy_context().run,
                lambda: plain_call(
                    policies.summary_prompt(transcript),
                    scope=f"hcm/{run_id}/{path}/summary",
                    model=str(options["summary_model"] or ""),
                ),
            )
            store.put("summary", run_id, path, summary)
        reached = state.reached
        if spec is None:  # the root: record the run's limits and let its state go
            record = {"limits": run_limits, "reached": reached, "usd_added": state.usd_added}
            store.put("result", run_id, "root#limits", json.dumps(record))
            limits.forget(run_id)
        return {
            "answer": run.answer,
            "path": path,
            **({"limit_reached": reached} if reached else {}),
            **({"usd_added": state.usd_added} if spec is None and state.usd_added else {}),
            "policy": policy,
            "children": children.value,
            "llm_query_models": sorted({call["model"] for call in model_calls}),
            **({"summary_model": summary_model} if summary_model else {}),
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


def _active_session() -> str:
    from clio_agent.gact import context as gctx  # noqa: PLC0415

    return str(gctx.active_session_id() or "")
