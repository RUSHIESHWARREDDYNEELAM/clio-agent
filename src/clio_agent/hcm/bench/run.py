"""Run OOLONG questions through HCM and the normal agent in a running CLIO.

    uv run python -m clio_agent.hcm.bench.run --questions 0-9 \\
        --conditions P1,P2,P3,direct --model claude-sonnet-5-5 --max-usd 10 \\
        --out results/oolong.jsonl

Each question and condition is one CLIO session on a benchmark agent (the bench
marketplace, installed on first use): ``hcm`` runs the hcm flow with the condition's
policy, ``hcm-direct`` is the normal agent given the same prompt (design doc,
"Evaluation"). The session's first message is the flow's input, so the context window
never passes through a chat model. Runs nobody watches do not ask for more budget: they
stop at ``--max-usd`` (``ask_more_usd`` false).

One JSONL row per run, written as it finishes: the question, condition, answer, OOLONG
score, tokens and cost (summed over every session of the run, from CLIO's records),
wall time and number of child agents. A row already in ``--out`` is not run again.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from clio_agent.hcm.bench import oolong

MARKETPLACE = Path(__file__).resolve().parent / "marketplace"
MARKETPLACE_NAME = "hcm-bench"
POLICIES = ("P1", "P2", "P3")
#: A run that was stopped (Stop in CLIO, or cancelled): the runner stops too, instead
#: of going on to the next condition.
STOPPED = "stopped"
CONDITIONS = (*POLICIES, "direct")


class Clio:
    """The few CLIO REST calls the runner needs."""

    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, body: Any = None) -> Any:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            raw = response.read()
        return json.loads(raw) if raw else {}

    def ensure_marketplace(self) -> None:
        listed = self.call("GET", "/v1/plugins/marketplaces")
        rows = listed.get("marketplaces", listed) if isinstance(listed, dict) else listed
        names = {str(row.get("name")) for row in rows or [] if isinstance(row, dict)}
        if MARKETPLACE_NAME not in names:
            self.call("POST", "/v1/plugins/marketplaces", {"source": str(MARKETPLACE)})
        self.call("POST", f"/v1/plugins/marketplaces/{MARKETPLACE_NAME}/trust", {})

    def start(self, agent: str, model: str, title: str, text: str) -> str:
        session = self.call(
            "POST",
            "/v1/sessions",
            {
                "title": title,
                "model": {"provider_id": "claude_code", "model_id": model},
                "metadata": {"agent_ref": f"{MARKETPLACE_NAME}/{agent}"},
            },
        )
        sid = str(session["id"])
        self.call(
            "POST", f"/v1/sessions/{sid}/messages", {"parts": [{"type": "text", "text": text}]}
        )
        return sid

    def messages(self, sid: str) -> list[dict[str, Any]]:
        return list(
            self.call("GET", f"/v1/sessions/{sid}/messages?limit=200").get("messages") or []
        )

    def cancel_tree(self, sid: str) -> int:
        """Cancel a run and every child of it still running; how many were cancelled."""
        running = [
            str(s["id"]) for s in self.family(sid) if s.get("status") in ("running", "stopping")
        ]
        for session in running:
            try:
                self.call("POST", f"/v1/sessions/{session}/cancel", {})
            except urllib.error.URLError:
                pass
        return len(running)

    def family(self, sid: str) -> list[dict[str, Any]]:
        listed = self.call("GET", f"/v1/sessions?family_of={sid}")
        return list(listed.get("sessions", listed) if isinstance(listed, dict) else listed)

    def wait_answer(self, sid: str, timeout_s: float) -> dict[str, Any]:
        """The run's final assistant message, once the session has settled."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            done = [
                m
                for m in self.messages(sid)
                if m.get("role") == "assistant"
                and m.get("stop_reason")
                and not (m.get("metadata") or {}).get("live")
            ]
            statuses = {s.get("id"): s.get("status") for s in self.family(sid)}
            if done and statuses.get(sid) != "running":
                return done[-1]
            time.sleep(5)
        raise TimeoutError(f"session {sid} did not finish within {timeout_s:.0f} s")


def text_of(message: dict[str, Any]) -> str:
    """The reply's last text part: a run's model calls all stream into one message, so
    earlier text parts are other calls (the child task, notes), not the answer."""
    texts = [str(p.get("text", "")) for p in message.get("parts", []) if p.get("type") == "text"]
    return texts[-1] if texts else ""


def usage(clio: Clio, sid: str) -> dict[str, Any]:
    """Tokens and cost over every session of the run (CLIO's records), and its children."""
    tokens_in = tokens_out = 0
    cost = 0.0
    sessions = clio.family(sid)
    for session in sessions:
        for message in clio.messages(str(session["id"])):
            if message.get("role") != "assistant":
                continue
            tokens = message.get("tokens") or {}
            tokens_in += int(tokens.get("input") or 0)  # input already holds cached tokens
            tokens_out += int(tokens.get("output") or 0)
            cost += float(message.get("cost_usd") or 0.0)
    children = sum(1 for s in sessions if str(s.get("title", "")).startswith("root/"))
    return {
        "tokens_input": tokens_in,
        "tokens_output": tokens_out,
        "tokens": tokens_in + tokens_out,
        "cost_usd": round(cost, 6),
        "children": children,
        "sessions": len(sessions),
    }


def question_ids(spec: str, available: int) -> list[int]:
    """'0-9' or '0,3,7' or 'all'."""
    if spec == "all":
        return list(range(available))
    ids: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            low, high = part.split("-", 1)
            ids += range(int(low), int(high) + 1)
        elif part.strip():
            ids.append(int(part))
    bad = [i for i in ids if not 0 <= i < available]
    if bad:
        raise SystemExit(f"question ids out of range 0-{available - 1}: {bad}")
    return ids


def done_keys(out: Path) -> set[tuple[int, str]]:
    if not out.exists():
        return set()
    keys = set()
    for line in out.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            keys.add((int(row["question"]), str(row["condition"])))
    return keys


def run_one(
    clio: Clio, row: dict[str, Any], index: int, condition: str, args: argparse.Namespace
) -> dict[str, Any]:
    options: dict[str, Any] = {}
    agent = "hcm-direct"
    if condition in POLICIES:
        agent = "hcm"
        options = {"policy": condition, "max_usd": args.max_usd, "ask_more_usd": False}
        if args.max_wallclock_s:
            options["max_wallclock_s"] = args.max_wallclock_s
        if args.llm_query_model:
            options["llm_query_model"] = args.llm_query_model
        if args.parallel_children:
            options["parallel_children"] = args.parallel_children
        if args.summary_model and condition == "P2":
            options["summary_model"] = args.summary_model
    text = json.dumps(oolong.request(row, options), ensure_ascii=False)
    started = time.monotonic()
    sid = clio.start(agent, args.model, f"OOLONG q{index} {condition}", text)
    error = ""
    answer = ""
    try:
        try:
            message = clio.wait_answer(sid, args.timeout_s)
        except KeyboardInterrupt:
            # Ctrl+C on the runner stops this run and its children in CLIO as well.
            cancelled = clio.cancel_tree(sid)
            print(f"\nstopped: cancelled {cancelled} running session(s) of {sid}", flush=True)
            raise
        answer = text_of(message)
        if message.get("stop_reason") == "error":
            error = "the run ended with an error"
        elif message.get("stop_reason") == "cancelled":
            error = STOPPED
    except TimeoutError as exc:
        error = str(exc)
    wall = round(time.monotonic() - started, 1)
    scored_line = oolong.answer_line(answer)
    score, parsed, confidence = oolong.score(row["answer"], row["answer_type"], scored_line)
    official, official_parsed, _ = oolong.score(row["answer"], row["answer_type"], answer)
    return {
        "question": index,
        "row_id": row["id"],
        "task": row["task"],
        "answer_type": row["answer_type"],
        "condition": condition,
        "model": args.model,
        "session": sid,
        "gold": row["answer"],
        "answer": answer,
        "scored_line": scored_line,
        "parsed": parsed,
        "parse_confidence": confidence,
        "score": round(score, 4),
        "official_score": round(official, 4),
        "official_parsed": official_parsed,
        "wall_s": wall,
        "error": error,
        **usage(clio, sid),
    }


def rescore(path: Path) -> list[dict[str, Any]]:
    """Score every saved answer again (same rule as a new run) and rewrite the file."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for row in rows:
        line = oolong.answer_line(row.get("answer", ""))
        score, parsed, confidence = oolong.score(row["gold"], row["answer_type"], line)
        official, official_parsed, _ = oolong.score(
            row["gold"], row["answer_type"], row.get("answer", "")
        )
        row.update(
            scored_line=line,
            parsed=parsed,
            parse_confidence=confidence,
            score=round(score, 4),
            official_score=round(official, 4),
            official_parsed=official_parsed,
        )
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return rows


def summarize(rows: Iterable[dict[str, Any]]) -> str:
    by: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by.setdefault(row["condition"], []).append(row)
    lines = [
        f"{'condition':10} {'n':>3} {'score':>6} {'official':>8} {'tokens':>10} "
        f"{'cost $':>8} {'wall s':>7}"
    ]
    for condition in CONDITIONS:
        got = by.get(condition) or []
        if not got:
            continue
        n = len(got)
        lines.append(
            f"{condition:10} {n:>3} {sum(r['score'] for r in got) / n:>6.3f} "
            f"{sum(r.get('official_score', 0) for r in got) / n:>8.3f} "
            f"{sum(r['tokens'] for r in got) / n:>10.0f} {sum(r['cost_usd'] for r in got) / n:>8.4f} "
            f"{sum(r['wall_s'] for r in got) / n:>7.1f}"
        )
    return "\n".join(lines) + (
        "\n(averages per question; score: the answer line, official: OOLONG's parser on "
        "the whole reply)"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", default="0", help="'0-9', '0,3,7' or 'all' (50)")
    parser.add_argument("--conditions", default="P1,P2,P3,direct")
    parser.add_argument("--model", default="claude-sonnet-5-5", help="Claude Code model id")
    parser.add_argument("--max-usd", type=float, default=10.0, help="cap per run (0: none)")
    parser.add_argument("--max-wallclock-s", type=float, default=0.0)
    parser.add_argument("--llm-query-model", default="")
    parser.add_argument("--summary-model", default="")
    parser.add_argument("--timeout-s", type=float, default=3600.0)
    parser.add_argument("--out", default="results/oolong.jsonl")
    parser.add_argument("--base-url", default="http://127.0.0.1:17800")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--dataset", default="trec_coarse")
    parser.add_argument("--context-len", type=int, default=131_072)
    parser.add_argument("--rescore", action="store_true", help="re-score --out and stop")
    parser.add_argument(
        "--parallel-children", type=int, default=0, help="children at once (0: the flow's 4)"
    )
    args = parser.parse_args(argv)
    if args.rescore:
        print(summarize(rescore(Path(args.out))))
        return 0

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}; choose from {', '.join(CONDITIONS)}")
    rows = oolong.load_rows(args.split, args.dataset, args.context_len)
    ids = question_ids(args.questions, len(rows))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    skip = done_keys(out)
    clio = Clio(args.base_url)
    try:
        clio.ensure_marketplace()
    except urllib.error.URLError as exc:
        raise SystemExit(f"CLIO is not reachable at {args.base_url}: {exc}") from exc

    finished: list[dict[str, Any]] = []
    for index in ids:
        for condition in conditions:
            if (index, condition) in skip:
                continue
            result = run_one(clio, rows[index], index, condition, args)
            if result["error"] == STOPPED:
                # Stopped from CLIO: stop here, and leave no child of it running.
                left = clio.cancel_tree(result["session"])
                print(
                    f"q{index} {condition} was stopped; the runner stops too "
                    f"(cancelled {left} session(s) still running). Not recorded.",
                    flush=True,
                )
                return 2
            with out.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            finished.append(result)
            print(
                f"q{index:<3} {condition:7} score={result['score']:<6} "
                f"official={result['official_score']:<6} "
                f"tokens={result['tokens']:<8} cost=${result['cost_usd']:<8} "
                f"wall={result['wall_s']}s children={result['children']}"
                + (f" ERROR {result['error']}" if result["error"] else ""),
                flush=True,
            )
    all_rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line]
    print(summarize(all_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
