# HCM: hierarchical context management for recursive agents

HCM is a CLIO flow, `hcm`, that answers questions over inputs too long to read at once.
The input stays in a Python sandbox as a variable. The agent splits it across child
agents and combines their answers. A **context policy** decides what each child hands
back to its parent with its answer:

| Policy | The parent receives |
|---|---|
| `P1` | the answer and the child's full history: every step, the code it ran and what it printed |
| `P2` | the answer and a summary of that history, written by a separate model call |
| `P3` | the answer and a pointer to the history in CLIO Core; the parent calls `load(pointer)` to read it |

This guide covers how HCM works, how to run it, and how to reproduce the OOLONG
evaluation.

## How the data moves

1. **The input becomes a variable.** A request is the first message of a CLIO session.
   For OOLONG, that message is the JSON `{"context": ..., "question": ..., "options": {...}}`.
   - The flow stores the raw input in CLIO Core.
   - It injects `context` once into the root's sandbox, which is DSPy's
     `PythonInterpreter`: Deno and Pyodide, with no host filesystem or network.
   - The root model receives the question, not the input. It sees the input only through
     what its own code prints, and each `python` call returns at most 8,000 characters.
2. **Children get their data by pointer.**
   - The data for each child is written to CLIO Core as `data:<run>/<path>`.
   - The child is started as a CLIO child task (`ctx.call` on the same flow). Its input
     carries only the task, that pointer and the run's options.
   - The child loads the data into its own sandbox as `data`.
   - Data never passes through a model's conversation on its way down.
3. **Answers come back into the parent's sandbox.** Each child's answer, plus what the
   policy adds, returns to the parent as a Python value.

**How text is split** (`split_mode="code"`, the default):
- Code cuts the text into consecutive pieces of `chunk_chars` characters (8,000).
- One model call writes the child task once. It sees the question and the first 2,000
  characters of the input.
- Every piece goes to a child with that same task, `parallel_children` at a time.
- The root agent then combines the results.

The child task is saved per question and reused, so P1, P2 and P3 runs of the same
question differ only in the policy.

**How far recursion goes:**
- Text children and graph nodes do not create children of their own.
- A tree node does, unless it is a leaf.
- A whole graph and other structured data do.

**What the sandbox provides:**

| Function | What it does |
|---|---|
| `rlm_query(task, data)` | starts a child |
| `rlm_query_batched(tasks, datas)` | starts several children |
| `llm_query(prompt)` | one plain model call |
| `llm_query_batched(prompts)` | several plain model calls |
| `load(pointer)` | under P3 only: reads a record of this run from CLIO Core |

## Code map

| Path | What it is |
|---|---|
| `src/clio_agent/plugins/builtin/hcm/ai.iowarp.clio/flows/hcm.py` | the `hcm` flow: root and child, splitting, the policy hand-back |
| `src/clio_agent/plugins/builtin/hcm/ai.iowarp.clio/flows/direct.py` | the `direct` baseline flow |
| `src/clio_agent/hcm/agent.py` | runs one agent (CLIO's ReAct, tools `python` and `submit`) in a fresh context; model-call safety |
| `src/clio_agent/hcm/sandbox.py` | the Python sandbox: input variable, host functions, print cap |
| `src/clio_agent/hcm/split.py` | text chunks, trees and graphs; stop rules |
| `src/clio_agent/hcm/policies.py` | what P1, P2 and P3 return |
| `src/clio_agent/hcm/transcript.py` | an agent's history as text |
| `src/clio_agent/hcm/store.py` | records in CLIO Core (`hcm` namespace) and pointers |
| `src/clio_agent/hcm/limits.py` | run limits and the hidden budget |
| `src/clio_agent/hcm/prompts.py` | the agents' instructions |
| `src/clio_agent/hcm/bench/oolong.py` | OOLONG-synth loader and scorer |
| `src/clio_agent/hcm/bench/run.py` | the OOLONG runner |
| `src/clio_agent/hcm/bench/demo.py` | small demonstration runs |
| `tests/test_hcm/` | tests; they use scripted models and need no model access |

## Options

Set options in the request's `options`; every child inherits them. `policy` is required.

**Main options:**

| Option | Default | Meaning |
|---|---|---|
| `policy` | none (required) | `P1`, `P2` or `P3` |
| `max_iters` | 20 | steps per agent |
| `chunk_chars` | 8,000 | characters per text piece |
| `split_mode` | `code` | `code`: code splits the text; `model`: the root agent splits it |
| `parallel_children` | 4 | children of one agent running at once |
| `reuse_child_task` | true | write the child task once per question and reuse it |
| `llm_query_model`, `summary_model` | the run's model | another model for `llm_query` and for P2's summaries |

**Safety settings:** `llm_query_max_tokens`, `agent_max_tokens` (reply caps),
`call_timeout_s`, `llm_query_parallel` and `child_answer_chars`. Their defaults are in
`flows/hcm.py`.

**Limits:** `max_depth`, `max_wallclock_s`, `max_tokens`, `max_usd`, `max_llm_calls`,
`max_children` and `max_fanout`. The default for each is 0, meaning no limit.
- When `max_usd` is reached, the run asks the person whether to add more, unless
  `ask_more_usd` is false.

## Running it

### Prerequisites

- `uv`, and Python 3.12 or newer.
- Deno, for the sandbox.
- A model provider configured in CLIO. The runs below used Claude Code models through
  a Claude Code subscription.

### Run the tests

```bash
uv run --frozen pytest tests/test_hcm -q
```

### Start CLIO from this branch

```bash
CLIO_AGENT_HOME=$HOME/clio-hcm-home CLIO_CLAUDE_CODE_MAX_CONCURRENT_PROCESSES=12 uv run clio-agent serve
```

- `CLIO_AGENT_HOME` keeps this CLIO's data apart from any other installation.
- `CLIO_CLAUDE_CODE_MAX_CONCURRENT_PROCESSES` raises CLIO's limit on parallel Claude Code
  processes; the default is 4. With 4, children queue behind each other.
- To use a Claude Code subscription rather than API billing, start the server with
  `ANTHROPIC_API_KEY` unset (`env -u ANTHROPIC_API_KEY ...`).
- The runner expects the server at `http://127.0.0.1:17800`. Use `--base-url` for
  another address.

### Run a demonstration

```bash
CLIO_AGENT_HOME=$HOME/clio-hcm-home uv run python -m clio_agent.hcm.bench.demo --model claude-haiku-5-5 --report demo.md
```

This makes five small runs:
- text split into pieces, under each of P1, P2 and P3;
- a three-level tree;
- a graph.

The report shows the tree of agents, what each child was given and answered, and what
came back to the parent. `CLIO_AGENT_HOME` must match the running server's, so the
report can read CLIO Core.

## Reproducing the OOLONG evaluation

**Data:** OOLONG-synth (Bertsch et al., arXiv:2511.02817), dataset
`oolongbench/oolong-synth` at revision `81d2f8d9349f6ff329d695f9be494051e9f05cb9`.
- The runs used `trec_coarse`, the validation split, the 32K-token context length and
  all 50 questions.
- The loader downloads only the rows it needs and caches them in `~/.cache/hcm/oolong`;
  set `HCM_OOLONG_CACHE` to change that.

**Conditions:**

| Condition | What runs |
|---|---|
| `P1`, `P2`, `P3` | the `hcm` flow with that policy |
| `direct` | the same model given the whole input and question, with no tools and no children |

Each question and condition is one CLIO session.

**Command.** These are the settings of the reported run. It was run in two halves at
the same time against one server, `--questions 0-24` and `--questions 25-49`:

```bash
CLIO_AGENT_HOME=$HOME/clio-hcm-home uv run --frozen python -m clio_agent.hcm.bench.run \
  --questions all --conditions direct,P1,P2,P3 --model claude-haiku-5-5 \
  --context-len 32768 --parallel-children 8 --out results/oolong-50-32k.jsonl
```

- Every agent and model call used `claude-haiku-5-5`.
- The per-run cap was `--max-usd 10`, the default; no run came near it.
- A row already in `--out` is skipped, so an interrupted run resumes where it stopped.
- `--rescore` re-scores an existing file without running anything.

**Output.** The runner writes one JSON line per run. Each line holds:
- the question, condition, gold answer and reply;
- both scores;
- tokens, cost and wall time;
- the number of children.

**Scores:**
- `official_score`: OOLONG's own scorer on the whole reply. It is ported from
  `abertsch72/oolong`, `src/eval/eval_helpers.py`, at commit
  `0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c`. Its parser takes the text after the reply's
  last colon, so a right answer followed by an explanation that contains a colon scores 0.
- `score`: the same scorer, given only the reply's answer line. That is the last line
  starting with `Label:`, `Answer:`, `User:` or `Date:`.

Comparison, label and user questions score 1 if exact, otherwise 0. Counts score
`0.75 ** |error|`.

**Results of the reported run** (50 questions, 32K, `claude-haiku-5-5`, one run per
question and condition):

| Condition | Answer-line score | Official score | Exactly right | Tokens per run |
|---|---|---|---|---|
| direct | 0.250 | 0.140 | 12 | 74,873 |
| P1 | 0.801 | 0.345 | 37 | 521,172 |
| P2 | 0.766 | 0.370 | 35 | 668,670 |
| P3 | 0.680 | 0.372 | 32 | 565,442 |

Expect some variation on a rerun: these are single runs of a sampled model.

## Known limitations

- **Answer format.** HCM replies often add text with a colon after the answer, which the
  official parser then reads as the answer. This is why the official score is below the
  answer-line score.
- **Piece boundaries.** Splitting by characters can cut a record at a piece boundary, so
  counts can miss it or count it twice.
- **Text recursion depth.** Text is split one level deep. Very large text inputs make many
  children under one root.
- **How the input arrives.** The input comes as the session's first message. Very large
  inputs would need a file or a pointer instead.
- **Baseline.** The `direct` baseline has no tools. A baseline with Python and no children
  is not included yet.
