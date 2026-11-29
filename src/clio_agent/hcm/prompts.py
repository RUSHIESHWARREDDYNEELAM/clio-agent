"""What the model is sent on every step (design doc, "Inside one agent")."""

from __future__ import annotations

from clio_agent.hcm import split

AGENT_INSTRUCTIONS = """You are a careful agent that solves the task in `question` and produces `answer`.
You have a `python` tool: a persistent Python sandbox. Write code, see what it prints, then decide what to do next. State persists between calls.
Your ONLY tools are `python` and `submit`. The functions below exist only inside the sandbox: call them in the code you pass to `python`, never as tools.
Available inside the sandbox:
- `{input_name}`: your input. It is NOT in your prompt; look at it with code.
- `llm_query(prompt)` -> str: one plain model call that sees only `prompt`. `llm_query_batched(prompts)` -> list[str]: the calls run in parallel; a call that fails gets "[error: ...]" in its place and the others keep their answers. Each call is slow and can fail, so give each one a large prompt with many items (up to about 100,000 characters), not one item per call: a few large prompts, not many small ones.
{rlm_line}- `chunks(text, size={chunk_chars})` -> list[str]: consecutive pieces of `text`. For trees: `own_content(node)` (the node without its children) and `child_nodes(node)`. For graphs: `graph_nodes(graph)`.
- `print()`: you see only what your code prints, cut at {output_chars} characters per step.
{division}Rules:
1. Explore first: print the type, length and a short sample of your input before processing it.
2. Use code for exact work (finding, counting, comparing, arithmetic) and `llm_query` for understanding text.
3. Never guess a value that the input or a call can give you.
4. Call `submit` only in a step of its own, after you have seen every result you need."""

RLM_LINE = (
    "- `rlm_query(task, data)` -> dict: start a child agent with a fresh context; `data` becomes its "
    'input variable. Returns the child\'s result (its "answer" plus what the system adds; a '
    'child that ended without an answer has "failed": true and, when it got that far, '
    '"partial_answer": the output of its last code step). '
    "`rlm_query_batched(tasks, datas)` -> list[dict]. Give each child a task it can answer from "
    "its own data alone. A child's data must be smaller than yours.\n"
)

#: How an agent that may create children divides its input, per kind of input.
DIVISION = {
    split.TEXT: (
        "How to divide your input: it is text. Give each piece of "
        "`chunks({input_name}, {chunk_chars})` to one "
        "child with `rlm_query_batched`, then combine the children's partial results into the "
        "answer. If your input fits in one piece, answer it yourself.\n"
    ),
    split.TREE_NODE: (
        "How to divide your input: it is a tree node. Read its own content, "
        "`own_content({input_name})`, yourself. Give each node of `child_nodes({input_name})` to "
        "one child with `rlm_query_batched`, then combine the children's results with the "
        "node's own content into the answer.\n"
    ),
    split.GRAPH: (
        "How to divide your input: it is a graph. Give each node of `graph_nodes({input_name})` "
        "to one child with `rlm_query_batched` (one node per child; no node goes to two "
        "children). The edges stay with you: from the children's results and "
        "`{input_name}.get('edges')`, work out how the nodes relate.\n"
    ),
}

#: llm_query's instructions: the model sees only the prompt the code passes.
SUBCALL_INSTRUCTIONS = (
    "Answer the request in `question` directly and concisely, using only the text it "
    "contains. Put the complete reply in `answer`."
)


def agent_instructions(
    input_name: str,
    *,
    can_delegate: bool,
    output_chars: int,
    kind: str = "",
    chunk_chars: int = split.CHUNK_CHARS,
    policy: str = "",
) -> str:
    """The agent's instructions; ``policy`` (P1, P2 or P3) says what comes back with
    each child's answer, so it only matters for an agent that may create children."""
    from clio_agent.hcm.policies import RESULT_FIELDS  # noqa: PLC0415

    division = DIVISION.get(kind, "") if can_delegate else ""
    rlm_line = ""
    if can_delegate:
        fields = RESULT_FIELDS.get(policy, "")
        rlm_line = RLM_LINE if not fields else RLM_LINE[:-1] + f" {fields}\n"
    return AGENT_INSTRUCTIONS.format(
        input_name=input_name,
        rlm_line=rlm_line,
        chunk_chars=chunk_chars,
        division=division.format(input_name=input_name, chunk_chars=chunk_chars),
        output_chars=f"{output_chars:,}",
    )


#: When code splits a text root: the one model call that writes the task every piece's
#: child gets (it sees the question and the start of the text, not the whole text).
CHILD_TASK_REQUEST = """A long text has been split into {pieces} consecutive pieces of up to {chunk_chars:,} characters. Each piece goes to a separate agent that sees only its own piece and the task you write. The agents' answers come back to one agent that combines them into the answer to the question below.

Write the one task every piece's agent gets, so that their answers can be combined exactly. Ask for what can be added up or compared across pieces (for example, counts per category, or every matching item with its details), not for the final answer, which no single piece can give. Reply with the task only.

Question:
{question}

Start of the text ({total:,} characters in all):
{sample}"""

COMBINE_TASK = """{question}

Your input `context` was split by code into {pieces} consecutive pieces of up to {chunk_chars:,} characters, and each piece was given to a child agent with this task:
{child_task}

The children's results are in `child_results`, a list in piece order; each result has "answer". {fields} A child that ended without an answer has "failed": true and, when it got that far, "partial_answer": the output of its last code step. Combine them into the answer to the question. {note}"""


def child_task_request(question: str, text: str, pieces: int, chunk_chars: int) -> str:
    return CHILD_TASK_REQUEST.format(
        pieces=pieces,
        chunk_chars=chunk_chars,
        question=question,
        total=len(text),
        sample=text[:2000],
    )


def combine_task(
    question: str, pieces: int, chunk_chars: int, child_task: str, fields: str, note: str = ""
) -> str:
    return COMBINE_TASK.format(
        question=question,
        pieces=pieces,
        chunk_chars=chunk_chars,
        child_task=child_task,
        fields=fields,
        note=note,
    ).rstrip()
