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
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from clio_agent.hcm import limits, policies, prompts, split, store
from clio_agent.hcm.agent import (
    AGENT_MAX_TOKENS,
    CALL_TIMEOUT_S,
    LLM_QUERY_MAX_TOKENS,
    plain_call,
    run_agent,
)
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
    "split_mode",
    "parallel_children",
    "reuse_child_task",
    "llm_query_max_tokens",
    "agent_max_tokens",
    "call_timeout_s",
    "llm_query_parallel",
    "child_answer_chars",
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
    #: How a text root longer than one chunk is divided (decided 2026-11-26): "code"
    #: splits it into consecutive chunks and gives each to a child (one model call
    #: writes the child task; the root agent then combines the results); "model" leaves
    #: the split to the root agent (decision 8, superseded for text).
    split_mode: str = "code"
    #: How many children of one agent run at the same time (decided 2026-11-26): text
    #: pieces and graph nodes are independent, so they run in parallel; tree nodes stay
    #: one after another (depth first, design doc). 1 = always one after another.
    parallel_children: int = 4
    #: Write the child task once per question and reuse it in every later run of the
    #: same question (P1, P2, P3), so the runs differ only in the policy (2026-11-26).
    reuse_child_task: bool = True
    llm_query_model: str = ""
    summary_model: str = ""
    #: Reply cap of one ``llm_query`` call, in tokens (decided 2026-11-26, after the
    #: RLM repo's sub-call cap): a reply that loops ends here, not at the model's own
    #: limit. 0: no cap.
    llm_query_max_tokens: int = LLM_QUERY_MAX_TOKENS
    #: Reply cap of each of an agent's own steps, in tokens (2026-11-26; the RLM
    #: repo's 32,768). 0: no cap.
    agent_max_tokens: int = AGENT_MAX_TOKENS
    #: Time limit of every model call, in seconds: each step of an agent, each
    #: ``llm_query``, the child-task call and P2's summary call (2026-11-26, the RLM
    #: repo's client timeout). A call past it is cancelled and sent once more, then
    #: fails: in a batch only its own slot; in an agent's step, that agent. 0: no limit.
    call_timeout_s: float = CALL_TIMEOUT_S
    #: How many calls of one ``llm_query_batched`` run at the same time (2026-11-26).
    llm_query_parallel: int = 8
    #: Longest answer a child sends up, in characters; a longer one is cut with a note
    #: (2026-11-26: a child once submitted 172,944 characters of repeated text). 0: no cut.
    child_answer_chars: int = 20_000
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
        # One HCM run per conversation, and never again once it has ended. Seen live: a
        # cancelled child's notice woke the parent and a new run started; and a stopped
        # run came back as the same run and replayed its children. Only a run still in
        # progress may be re-attached; when this flow exits in any way (done, failed or
        # stopped), the run is marked ended.
        session = _active_session()
        run_id = str(ctx.run_id)
        allowed, why = store.may_run(session, run_id)
        if not allowed:
            return {"answer": f"({why}; a later turn does not start it again)", "refused": why}
        store.start_session(session, run_id)
        try:
            return await self._run(task, ctx)
        finally:
            store.end_session(session, run_id)

    async def _run(self, task: Any, ctx: Any) -> Any:
        spec = _child_spec(task)
        if spec is None:
            # The root: the whole prompt stays in the sandbox; the task only points at it.
            options = {name: getattr(self, name) for name in RUN_OPTIONS}
            run_id, path, input_name = str(ctx.run_id), "root", "context"
            root_session = _active_session()
            text = _as_text(task)
            store.put("input", run_id, path, text)
            given = split.root_request(text)
            if given is not None:
                # {"context", "question", "options"}: the context goes to the sandbox, the
                # question is the task (as in the RLM paper), the options set the run.
                value: Any = split.parse_root_input(given["context"])
                question = given["question"]
                options.update(_run_options(given.get("options") or {}))
            else:
                # A tree or graph given as JSON becomes that object; anything else stays text.
                value = split.parse_root_input(text)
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
        progress = _Progress(run_id, path)
        call_timeout = float(options.get("call_timeout_s") or 0)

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
            answer = _cut(_answer(result), int(options.get("child_answer_chars") or 0))
            return {"answer": answer, **returned}

        def failed_child(child_path: str, error: BaseException) -> dict[str, Any]:
            """A child that ended without an answer (failed, cancelled, timed out): the
            reason, and the output of its last code step, so its work is not all lost."""
            failed: dict[str, Any] = {
                "answer": f"[no result: {error or type(error).__name__}]",
                "failed": True,
            }
            last = store.progress(run_id, child_path).get("output", "")
            if last:
                failed["partial_answer"] = last
            return failed

        def prepare(task: str, data: Any) -> tuple[str, str, str]:
            """Check one child's data and store it: (task, data pointer, child path)."""
            rules.check(data)  # shrink rule; no graph node twice
            child_path = f"{path}/c{children.next()}"
            data_ref = store.put("data", run_id, child_path, json.dumps(data, ensure_ascii=False))
            return str(task), data_ref, child_path

        async def start_many(jobs: list[tuple[str, str, str]], at_once: int) -> list[Any]:
            """Start the children, ``at_once`` at a time; results (or the refusal or
            error each one met) come back in the jobs' order."""
            gate = asyncio.Semaphore(max(1, at_once))

            async def one(job: tuple[str, str, str]) -> Any:
                async with gate:
                    # A run-wide limit can be reached while other children run.
                    await asyncio.to_thread(contextvars.copy_context().run, guard.check_run)
                    try:
                        return await start_child(*job)
                    except limits.LimitReached:
                        raise
                    except BaseException as error:
                        current = asyncio.current_task()
                        if current is not None and current.cancelling():
                            raise  # this agent itself is being stopped
                        return failed_child(job[2], error)

            return list(await asyncio.gather(*(one(job) for job in jobs), return_exceptions=True))

        def at_once_for(data_kind: str) -> int:
            if data_kind == split.TREE_NODE:
                return 1  # tree nodes: one after another, depth first (design doc)
            return max(1, int(options.get("parallel_children") or 1))

        def start_one(task: str, data: Any) -> dict[str, Any]:
            job = prepare(task, data)
            future = asyncio.run_coroutine_threadsafe(start_many([job], 1), loop)
            (result,) = future.result()
            if isinstance(result, BaseException):
                raise result
            return result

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
            jobs = [prepare(t, d) for t, d in zip(tasks, datas, strict=True)]
            at_once = at_once_for(split.kind_of(value))
            future = asyncio.run_coroutine_threadsafe(start_many(jobs, at_once), loop)
            return [
                {"answer": f"[{result}]"} if isinstance(result, BaseException) else result
                for result in future.result()
            ]

        def llm_query(prompt: str) -> str:
            if not prompt:
                raise ValueError("prompt cannot be empty")
            guard.before_llm_call()
            name = f"q{queries.next()}"
            progress.call_started(name)
            try:
                answer, used = plain_call(
                    str(prompt),
                    scope=f"hcm/{run_id}/{path}/{name}",
                    model=str(options["llm_query_model"] or ""),
                    max_tokens=int(options.get("llm_query_max_tokens") or 0),
                    timeout_s=call_timeout,
                )
            finally:
                progress.call_ended(name)
            model_calls.append({"model": used, "prompt": str(prompt), "answer": answer})
            return answer

        def llm_query_batched(prompts: list) -> list:
            # Up to llm_query_parallel calls at once; answers come back in the prompts'
            # order. A call that fails (refused by a limit, timed out, an error) gets
            # its reason in its own slot; the other answers are kept (as in the RLM repo).
            prompts = list(prompts)

            def one(prompt: Any) -> str:
                try:
                    return llm_query(prompt)
                except limits.LimitReached as refused:
                    return f"[{refused}]"
                except Exception as error:  # noqa: BLE001 - kept in this prompt's slot
                    return f"[error: {error or type(error).__name__}]"

            at_once = max(1, min(len(prompts), int(options.get("llm_query_parallel") or 1)))
            if at_once == 1:
                return [one(prompt) for prompt in prompts]
            with ThreadPoolExecutor(max_workers=at_once, thread_name_prefix="hcm-q") as pool:
                calls = [pool.submit(contextvars.copy_context().run, one, p) for p in prompts]
                return [call.result() for call in calls]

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

        task, extra, preface = question, None, ""
        chunk_chars = int(options["chunk_chars"])
        split_mode = str(options.get("split_mode") or "code")
        if split_mode not in ("code", "model"):
            raise ValueError(f"split_mode must be code or model, not {split_mode!r}")
        if (
            spec is None
            and split_mode == "code"
            and split.kind_of(value) == split.TEXT
            and len(value) > chunk_chars
        ):
            # Code divides the text (design doc: consecutive chunks, one per child, all
            # on level 1); one model call writes the task every child gets; the root
            # agent then combines the children's results instead of dividing.
            pieces = split.chunks(value, chunk_chars)
            note = ""
            child_task = ""
            task_model = ""
            results: list[dict[str, Any]] = []
            failed: list[BaseException] = []
            task_key = store.child_task_key(question, value, chunk_chars)
            reuse = bool(options.get("reuse_child_task", True))
            try:
                guard.check_run()
                child_task = store.saved_child_task(task_key) if reuse else ""
                if child_task:
                    task_model = "reused: written by an earlier run of this question"
                else:
                    child_task, task_model = await asyncio.to_thread(
                        contextvars.copy_context().run,
                        lambda: plain_call(
                            prompts.child_task_request(question, value, len(pieces), chunk_chars),
                            scope=f"hcm/{run_id}/{path}/split-task",
                            timeout_s=call_timeout,
                        ),
                    )
                    task_model = f"written by one model call on {task_model}"
                    if reuse and child_task.strip():
                        store.save_child_task(task_key, child_task)
                guard.before_children(len(pieces))
                jobs = [prepare(child_task, piece) for piece in pieces]
                outcomes = await start_many(jobs, at_once_for(split.TEXT))
                results = [
                    {"answer": f"[no result: {o}]", "failed": True}
                    if isinstance(o, BaseException)
                    else o
                    for o in outcomes
                ]
                failed = [r for r in results if r.get("failed")]
                if failed:
                    note = (
                        f"{len(failed)} of {len(pieces)} pieces have no answer "
                        f"(the first: {failed[0]['answer']})."
                    )
            except limits.LimitReached as refused:
                note = f"No piece has a result: {refused}"
            extra = {"child_results": results}
            can_delegate = False  # text stays on level 1: the root combines, it does not split
            task = prompts.combine_task(
                question,
                len(pieces),
                chunk_chars,
                child_task or "(none: no child was started)",
                policies.RESULT_FIELDS[policy],
                note,
            )
            preface = (
                f"## Split by code\n{len(pieces)} pieces of up to {chunk_chars} characters; "
                f"{len(results) - len(failed)} children returned answers.\n"
                f"Child task ({task_model or 'none'}):\n"
                f"{child_task}"
            )
        context = contextvars.copy_context()
        run = await asyncio.to_thread(
            context.run,
            lambda: run_agent(
                scope=f"hcm/{run_id}/{path}",
                path=path,
                task=task,
                input_name=input_name,
                value=value,
                functions=functions,
                can_delegate=can_delegate,
                max_iters=int(options["max_iters"]),
                model_calls=model_calls,
                chunk_chars=chunk_chars,
                policy=policy,
                extra=extra,
                preface=preface,
                on_progress=progress.step_done,
                max_tokens=int(options.get("agent_max_tokens") or 0),
                timeout_s=call_timeout,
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
                    timeout_s=call_timeout,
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


class _Progress:
    """One agent's progress in CLIO Core (``progress`` record): its last code step's
    output and the ``llm_query`` calls running, each with the time it started. A child
    that never answers leaves its last output to its parent (``partial_answer``), and
    anyone can see how long a call has been running."""

    def __init__(self, run_id: str, path: str) -> None:
        self.run_id, self.path = run_id, path
        self.state: dict[str, Any] = {"step": 0, "output": "", "calls_running": {}}
        self._lock = threading.Lock()

    def _save(self) -> None:
        try:
            store.put_progress(self.run_id, self.path, self.state)
        except Exception:  # noqa: BLE001, S110 - progress is a convenience, never a failure
            pass

    def step_done(self, step: dict[str, Any]) -> None:
        with self._lock:
            self.state["step"] = step.get("step", 0)
            self.state["output"] = str(step.get("output", ""))
            self._save()

    def call_started(self, name: str) -> None:
        with self._lock:
            self.state["calls_running"][name] = time.time()
            self._save()

    def call_ended(self, name: str) -> None:
        with self._lock:
            self.state["calls_running"].pop(name, None)
            self._save()


def _cut(answer: str, limit: int) -> str:
    if limit <= 0 or len(answer) <= limit:
        return answer
    return answer[:limit] + f"\n[cut: the child's answer has {len(answer):,} characters]"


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


def _run_options(given: dict[str, Any]) -> dict[str, Any]:
    """Options given with the root's input: only the run options this flow knows."""
    unknown = sorted(set(given) - set(RUN_OPTIONS))
    if unknown:
        raise ValueError(f"unknown hcm options: {', '.join(unknown)}")
    return dict(given)
