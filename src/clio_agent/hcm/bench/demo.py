"""A small, readable demonstration of HCM in a running CLIO.

    CLIO_AGENT_HOME=<the running CLIO's home> uv run python -m clio_agent.hcm.bench.demo \\
        --model claude-haiku-5-5 --report ~/hcm-results/demo.md

(CLIO_AGENT_HOME must be the running CLIO's, or the report cannot read CLIO Core.)

Five small runs: text split by code into pieces and given to children in parallel
(8 pieces, one review each, under P1, P2 and P3, so the three policies can be compared on the same question and
the same child task), a three-level tree (depth first; leaves stop; an internal node
reads its own content) and a graph (one node per child; the parent works out the
relations from the edges). After each run the report reads, from CLIO Core, the tree
of agents, what each child was given and answered, and what came back to the parent
under the run's policy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from clio_agent.hcm.bench.run import Clio, text_of

REVIEWS = [
    "Review 1: The battery lasts all day and the screen is gorgeous.",
    "Review 2: It broke after one week and support never answered me.",
    "Review 3: Fast shipping, and it works exactly as described.",
    "Review 4: Terrible sound, cheap plastic, and my refund was refused.",
    "Review 5: Comfortable to hold and the camera takes sharp photos.",
    "Review 6: Stopped charging on day two; a complete waste of money.",
    "Review 7: Setup took one minute and it has worked perfectly since.",
    "Review 8: Good value for the price; I would buy it again.",
]
#: Each review padded to one 120-character piece, so code splits between reviews.
TEXT = "".join(review.ljust(120) for review in REVIEWS)
TEXT_QUESTION = "How many of these reviews are negative? Give your answer as 'Answer: <number>'."

TREE = {
    "title": "Company HQ",
    "text": "HQ has 5 staff.",
    "children": [
        {
            "title": "Sales",
            "text": "Sales has 3 staff.",
            "children": [
                {"title": "East office", "text": "East office has 2 staff.", "children": []},
                {"title": "West office", "text": "West office has 4 staff.", "children": []},
            ],
        },
        {"title": "Lab", "text": "Lab has 6 staff.", "children": []},
    ],
}
TREE_QUESTION = (
    "How many staff work in the whole company? Add up the staff of every unit, including "
    "the top one. Give every unit that has child units to a child agent with rlm_query, and "
    "tell each child agent to do the same for its own child units. Give your answer as "
    "'Answer: <number>'."
)

GRAPH = {
    "nodes": [
        {"id": "A", "text": "Alice works as a doctor in Boston."},
        {"id": "B", "text": "Bob teaches math at a school in Austin."},
        {"id": "C", "text": "Carol is a surgeon, a kind of doctor, in Austin."},
    ],
    "edges": [["A", "B", "friends"], ["B", "C", "siblings"]],
}
GRAPH_QUESTION = (
    "Which two doctors are connected through a chain of relationships, and through whom? "
    "Give each node to a child agent with rlm_query_batched and ask it for the person's job; "
    "then use the edges to answer."
)

#: (name, what it shows, context, question, options, expected answer)
DEMOS: list[tuple[str, str, Any, str, dict[str, Any], str]] = [
    (
        "text-P1",
        "Text split by code into 8 pieces of 120 characters (one review each); 4 children at a time; P1",
        TEXT,
        TEXT_QUESTION,
        {"policy": "P1", "chunk_chars": 120},
        "3",
    ),
    (
        "text-P2",
        "The same question under P2: the child task is reused; each child's summary returns",
        TEXT,
        TEXT_QUESTION,
        {"policy": "P2", "chunk_chars": 120},
        "3",
    ),
    (
        "text-P3",
        "The same question under P3: pointers return; the parent can load() a transcript",
        TEXT,
        TEXT_QUESTION,
        {"policy": "P3", "chunk_chars": 120},
        "3",
    ),
    (
        "tree-P1",
        "A 3-level tree: depth first, leaves stop, an internal node reads its own content",
        json.dumps(TREE),
        TREE_QUESTION,
        {"policy": "P1"},
        "20",
    ),
    (
        "graph-P1",
        "A graph: one node per child, no node twice; the parent relates them by the edges",
        json.dumps(GRAPH),
        GRAPH_QUESTION,
        {"policy": "P1"},
        "Alice and Carol, through Bob",
    ),
]


def _short(text: Any, n: int = 160) -> str:
    one = " ".join(str(text).split())
    return one if len(one) <= n else one[: n - 1] + "…"


def latest_by_title(clio: Clio, title: str) -> str:
    """The newest finished conversation with this title, or ""."""
    listed = clio.call("GET", "/v1/sessions?limit=200")
    rows = listed.get("sessions") if isinstance(listed, dict) else listed
    found = [r for r in rows or [] if r.get("title") == title and r.get("status") != "running"]
    found.sort(key=lambda r: str(r.get("created_at", "")))
    return str(found[-1]["id"]) if found else ""


def report_run(name: str, about: str, sid: str, answer: str, expected: str) -> list[str]:
    """What the run did, read back from CLIO Core."""
    from clio_agent.hcm import policies, store  # noqa: PLC0415

    record = store.session_record(sid) or {}
    run_id = record.get("run", "")
    lines = [f"## {name}", f"_{about}_", "", f"- **Answer:** {_short(answer, 300)}"]
    lines.append(f"- **Expected:** {expected}")
    if not run_id:
        return [*lines, "- (no HCM run recorded for this conversation)", ""]
    limits_record = store.store().get("result", f"{run_id}/root#limits")
    policy = ""
    root_transcript = store.store().get("transcript", f"{run_id}/root")
    root_text = root_transcript.decode() if root_transcript else ""
    if "## Split by code" in root_text:
        split_note = root_text.split("## Split by code", 1)[1].split("\n## ", 1)[0]
        lines.append(f"- **Split by code:** {_short(split_note, 400)}")
    input_text = (store.store().get("input", f"{run_id}/root") or b"").decode()
    try:
        policy = json.loads(input_text).get("options", {}).get("policy", "")
    except ValueError:
        policy = ""
    lines += ["", "| Agent | Given (data) | Answer |", "|---|---|---|"]
    names = sorted(
        n.split("/", 1)[1]
        for n in store.store().scan_names("transcript")
        if n.startswith(f"{run_id}/")
    )
    for path in names:
        data = store.store().get("data", f"{run_id}/{path}")
        result = store.store().get("result", f"{run_id}/{path}")
        given = _short(json.loads(data), 90) if data else "(the whole input)"
        lines.append(f"| `{path}` | {given} | {_short(result.decode() if result else '', 90)} |")
    children = [p for p in names if p.count("/") == 1]
    if policy and children:
        child = children[0]
        returned = policies.returned_with_answer(policy, run_id, child)
        lines += ["", f"**What `{child}` sent back under {policy}** (besides its answer):", ""]
        for key, value in returned.items():
            lines.append(f"- `{key}`: {_short(value, 300)}")
            if key == "pointer":
                loaded = store.load(value, run_id)
                lines.append(
                    f"- `load({key})` returns {len(loaded):,} characters: {_short(loaded, 200)}"
                )
    if limits_record:
        lines.append(f"\n_Limits record:_ `{limits_record.decode()}`")
    return [*lines, ""]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--only", default="", help="comma-separated demo names")
    parser.add_argument("--report", default="demo.md")
    parser.add_argument("--base-url", default="http://127.0.0.1:17800")
    parser.add_argument("--timeout-s", type=float, default=900.0)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="start nothing: report the latest finished 'HCM demo <name>' conversations",
    )
    args = parser.parse_args(argv)
    only = {n.strip() for n in args.only.split(",") if n.strip()}
    clio = Clio(args.base_url)
    clio.ensure_marketplace()
    lines = ["# HCM demonstration", "", f"Model: Claude Code `{args.model}`.", ""]
    for name, about, context, question, options, expected in DEMOS:
        if only and name not in only:
            continue
        if args.report_only:
            sid = latest_by_title(clio, f"HCM demo {name}")
            if not sid:
                continue
            lines += report_run(name, about, sid, text_of(clio.wait_answer(sid, 5)), expected)
            continue
        text = json.dumps({"context": context, "question": question, "options": options})
        sid = clio.start("hcm", args.model, f"HCM demo {name}", text)
        print(f"{name}: started {sid}", flush=True)
        try:
            message = clio.wait_answer(sid, args.timeout_s)
            answer = text_of(message)
            if message.get("stop_reason") == "cancelled":
                print(f"{name}: stopped; the demo stops too", flush=True)
                clio.cancel_tree(sid)
                return 2
        except KeyboardInterrupt:
            clio.cancel_tree(sid)
            raise
        lines += report_run(name, about, sid, answer, expected)
        Path(args.report).expanduser().write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: done: {_short(answer, 120)}", flush=True)
    if args.report_only:
        Path(args.report).expanduser().write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"report: {Path(args.report).expanduser()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
