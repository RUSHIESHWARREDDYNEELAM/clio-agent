# HCM in CLIO: implementation plan

This plan builds the design in *HCM Design Proposal.docx* (Desktop, 2026-11-25) inside CLIO, on
the branch `hcm-recursive-agents` (in `~/clio-hcm`, started from `develop`). The design doc is
the source of truth; where this plan has to choose something the doc leaves open, the choice is
listed under **Decisions for you** and nothing else is added.

Deadline: presentation on Monday 2026-11-30, with a working implementation and first results.

---

## 1. What CLIO already gives us

These are in `develop` today; the plan uses them instead of building our own.

| Need in the design | What CLIO has | Where |
|---|---|---|
| ClioReAct agent with only `python` and `submit` | `ClioReAct(signature, tools, max_iters)`; `submit` is added automatically | `src/clio_agent/gact/agents/clio_react.py:155` |
| A place for our code that CLIO loads | A **plugin** with a **flow** (like the built-in `council` and `arena` flows) | `src/clio_agent/plugins/builtin/orchestration/`, guide in `docs/PLUGINS_AND_FLOWS.md` |
| Children as real CLIO work | `ctx.call(target, input)` / `ctx.gather(...)` inside a flow: each call is a CLIO task, durable, shown in the task view, resumed after a restart | `src/clio_agent/flows/context.py` |
| Limits that default to 0 = unlimited | Flow limits `max_depth`, `max_concurrency`, `max_model_calls`, `budget_tokens`, all default 0 | `docs/PLUGINS_AND_FLOWS.md` "Limits", `src/clio_agent/flows/limits.py`, `flows/budget.py` |
| Hidden budget (agent unaware), kill and resume | Flow budget is enforced by `ctx` before each new call; the model never sees it; a stopped run resumes from its checkpoint | `src/clio_agent/flows/budget.py`, "Durability and replay" in the guide |
| CLIO Core as storage | `ClioCoreStore(namespace=..., kinds=...)` with `put(kind, name, bytes)` / `get(kind, name)` | `src/clio_agent/arc/storage.py:429`, `arc/clio_core_writes.py:53` |
| A cheaper model for some calls | Secondary LM: same account, model override (used today for the `summarizer` role) | `src/clio_agent/lm/secondary.py:42` |
| Python sandbox | Not in CLIO. DSPy's `PythonInterpreter` (Deno + Pyodide) is installed with CLIO's DSPy, and Deno is on this Mac | `dspy.primitives.python_interpreter` |

---

## 2. How HCM connects to CLIO

HCM is a **CLIO plugin named `hcm`** with one **flow, `hcm`**, and one **agent class** that selects
it. Everything in the design runs inside that flow.

```
CLIO session  ──>  agent "hcm" (flow = hcm)
                      │
                      ▼
              HCM flow.forward(task, ctx)
                ├─ puts the prompt into a sandbox as `context`
                ├─ runs a ClioReAct agent with tools [python, submit]
                │     sandbox functions: llm_query, llm_query_batched,
                │                        rlm_query, rlm_query_batched, load
                └─ rlm_query(task, data) ──> ctx.call("hcm-child", {task, data})
                                                 │   (a CLIO child task, same flow, its own sandbox)
                                                 ▼
                                          child returns {answer + policy payload}
                                          into the parent's REPL as a variable
CLIO Core (ClioCoreStore, namespace hcm/<run_id>):
    input/root, data/<path>, transcript/<path>, result/<path>, summary/<path>
```

Why this way, in one line each (you need to be able to say these to Jaime):

- **Plugin + flow** is how CLIO adds a new way of running an agent; `council` and `arena` are
  built exactly like this.
- **Children through `ctx.call`** reuse CLIO's own child tasks: each child shows in CLIO's task
  view, the run survives a restart, and CLIO's flow limits and hidden budget apply to it for free.
- **Our own ClioReAct inside the flow** (instead of `ctx.react`) is what keeps the design's
  "only two tools": `ctx.react` would bring every tool of CLIO's `core` plugin.

---

## 3. Files to add (all on the branch)

```
src/clio_agent/plugins/builtin/hcm/
    plugin.json                          plugin manifest
    ai.iowarp.clio/plugin.py             Plugin("hcm")
    ai.iowarp.clio/flows/hcm.py          the HCM flow (root and child)
    ai.iowarp.clio/subagents/child.py    Subagent("hcm-child", flow="hcm")
src/clio_agent/hcm/
    __init__.py
    sandbox.py        sandbox per agent: input variable, host functions, 8,000-char print cap
    prompts.py        system instructions (doc: "What the model is sent on every step")
    split.py          text chunks, tree children, graph nodes; shrink rule check
    policies.py       P1 full history, P2 summary, P3 pointer
    store.py          CLIO Core layout for one run (ClioCoreStore namespace hcm/<run_id>)
    limits.py         run limits (all default 0) and their counters
    transcript.py     an agent's transcript as text (instructions, task, code, outputs)
src/clio_agent/hcm/bench/
    oolong.py         load OOLONG-synth trec_coarse (from Hugging Face, cached)
    score.py          exact match; numeric 0.75 ** |gold - answer|
    run.py            run N questions x {P1, P2, P3, baseline}, write results JSONL
tests/test_hcm/      unit tests per module + one end-to-end test with a scripted model
```

The agent class: add `class HCMAgent(Agent)` with `plugins = ["core", "hcm"]`, `flow = "hcm"`,
in the plugin (or in the marketplace if CLIO requires agents to live there; checked in step 1).

---

## 4. Build steps

Each step ends with a check you can run. Do them in order.

### Step 1: spike (Wednesday evening, about 2 hours)

Prove the three risky joins before writing the rest:

1. A minimal `hcm` plugin with a flow that builds `ClioReAct(sig, tools=[python])` and returns
   its answer. Run it from the Web UI with a small prompt.
2. From inside the sandbox's host function, call `ctx.call("hcm-child", ...)` and get the result
   back into the sandbox (the sandbox runs on a worker thread; the call has to be sent to the
   flow's event loop with `asyncio.run_coroutine_threadsafe(...).result()`).
3. `ClioCoreStore(namespace="hcm/<run_id>")`: put a blob, get it back.

**Check:** a 16,000-character prompt makes two child tasks visible in CLIO's task view, and the
root prints both answers.

If join 2 does not work, fall back to running children as in-process ClioReAct agents inside the
same flow (the old `hcm` code does this), and say so in the presentation.

### Step 2: sandbox and prompts (Thursday)

- `sandbox.py`: one `PythonInterpreter` per agent; `context` (root) or `data` (child) injected
  once; `python(code)` returns what the code printed, cut at 8,000 characters; functions
  `llm_query`, `llm_query_batched`, `rlm_query`, `rlm_query_batched`, `load`.
- `prompts.py`: the instructions as the doc lists them (sandbox, input is a variable, functions,
  rules: explore first, code for exact work, never guess, `submit` alone).
- `llm_query` runs on the run's model, or on the cheaper model when one is set (secondary LM).

**Check:** unit test with a scripted model: `print(len(context))` returns the length; output over
8,000 characters is cut.

### Step 3: dividing the input (Thursday)

- `split.py`
  - text: consecutive 8,000-character chunks (`chunk_chars`, default 8,000); text children do not
    get `rlm_query` (level 1 only, as in the doc).
  - tree: one child per child node, depth first; a leaf goes to one agent that cannot create
    children. An internal node's agent keeps the node's own content (all fields except
    `children`) in its sandbox, reads it itself, and combines it with its children's results.
  - graph: one node per child; a visited set so no node goes to two children.
  - shrink rule: `rlm_query` refuses `data` whose size is not strictly less than the caller's.

**Check:** unit tests: 16,000 chars gives 2 chunks, 16,001 gives 3; a 3-level tree gives agents
3 levels deep; no graph node is handed out twice; equal-size data is refused.

### Step 4: the three policies and CLIO Core (Thursday to Friday)

- `transcript.py`: the child's transcript (instructions, task, every code step and output).
- `policies.py`, what `rlm_query` returns into the parent's REPL:
  - P1: `{"answer", "history": <full transcript>}`
  - P2: `{"answer", "summary": <one separate model call on the transcript, cheaper model if set,
    no length limit>}`
  - P3: `{"answer", "pointer": "transcript/<path>"}`; the transcript is stored in CLIO Core and
    `load(pointer)` reads it in full.
- `store.py`: CLIO Core layout above. The root's input is stored when the run starts, each
  child's `data` when the child is created, each transcript and result when the child submits.

**Check:** the same scripted run under P1, P2 and P3 returns the same answer, with the payload of
each policy; `load()` of a P3 pointer returns the exact transcript.

### Step 5: limits (Friday)

- `limits.py`: `max_depth`, `max_wallclock_s`, `max_tokens`, `max_usd`, `max_llm_calls`,
  `max_children`, `max_fanout`, all default 0 (unlimited), set as flow options.
- Map onto CLIO where it already has the limit (`max_depth`, `budget_tokens`); count the rest
  ourselves. Check order: time, then tokens, then cost; record the first one reached with the run.
  Once reached, new children and `llm_query` calls are refused and agents answer with what they
  have.
- The agent does not see the budget (see Decisions, item 1).

**Check:** with `max_llm_calls=3`, the fourth call is refused and the reason is recorded.

### Step 6: OOLONG runner (Friday)

- `bench/oolong.py`: trec_coarse, validation split, 131,072 tokens, 50 questions (two windows of
  25); cached locally. Port from the existing `~/hcm/src/hcm/bench/oolong.py`.
- `bench/score.py`: exact match for label, date, user ID, comparison; numeric `0.75 ** |gold -
  answer|`.
- `bench/run.py`: for each question and each condition (P1, P2, P3, baseline), start a CLIO
  session on the `hcm` agent (baseline: the same model given the whole prompt), record answer,
  score, tokens, cost, wall time, number of children; write one JSONL row per run.

**Check:** 1 question x 4 conditions runs end to end and produces 4 scored rows.

### Step 7: first results (Saturday to Sunday)

- Run 10 questions x 4 conditions first; then all 50 if time and tokens allow (the doc plans 50).
- Table for the slides: OOLONG score, tokens, cost, time, per condition.

---

## 5. Cost check before running

One question at 131,072 tokens is about 500,000 characters, so about 63 children of 8,000
characters. Each child's calls carry its 8,000 characters plus instructions, so one condition is
roughly 0.5 to 1 million tokens per question, and the baseline is about 131,000 input tokens.
For 10 questions x 4 conditions that is on the order of 20 to 40 million tokens. Check the price
of the model you choose before running, and set a hidden budget (`max_usd`) on every run.

---

## 6. Decisions for you

These are open or contradictory in the doc. Each needs your answer before or during the step
shown.

1. **Budget (step 5). Decided 2026-11-25:** a hidden cap of $10 per run (`max_usd=10`, set
   for the run; the code default stays 0 = unlimited). The agent never sees it and has no
   `budget()`. When the cap is reached, CLIO asks the person (`ctx.ask`): "reached $10, add
   more?"; a yes adds $5 or $10 and the run continues from its checkpoint. In unattended
   OOLONG runs nobody answers, so the run stops at the cap and the stop is recorded.
   To do in the design doc: remove "An agent can call `budget()`" from Run limits.
2. **How children are run (step 1). Decided 2026-11-25:** as CLIO child tasks through
   `ctx.call`.
3. **Tree internal nodes (step 3). Decided 2026-11-25:** the internal node's own agent reads
   the node's own content (everything except its children) in its sandbox, and combines it with
   its children's results. To do in the design doc: add this to the Trees paragraph.
4. **Model (step 6).** Which model runs the agents and which cheaper model, if any, runs
   `llm_query` and P2 summaries. The baseline model needs a context window above 131,072 tokens.
5. **Children one after another or in parallel (step 2).** The doc says `rlm_query_batched` runs
   them one after another. With about 63 children per question this is slow; parallel would be
   a change to the doc.
6. **Number of questions for Monday (step 7).** 10 first, 50 later, as Jaime suggested?
7. **API key (step 6).** The runs need a model key; it was removed from your shell today.
8. **Who divides text (step 3). Decided 2026-11-25:** left to the model, as in the RLM paper. The prompt offers `chunks()` and `rlm_query`, but nothing forces a split; the code only enforces the stop rules. In a live test the root answered a 185-character text with code instead of splitting it. To do in the design doc: the Text paragraph says text is always divided; reword it.

---

## 7. Not in this plan

Trees and graphs get code and unit tests (step 3) but no benchmark, because OOLONG is text only.
OOLONG-real is the doc's second stage and comes after Monday.
