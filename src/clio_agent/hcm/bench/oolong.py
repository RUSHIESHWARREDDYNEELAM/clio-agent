"""OOLONG-synth (Bertsch et al., arXiv:2511.02817) for HCM (design doc: "What we use from
OOLONG": trec_coarse, validation split, 131,072 tokens, all 50 questions).

Data: the Hugging Face dataset ``oolongbench/oolong-synth`` pinned to one revision.
Loading reads only the parquet row groups that can match and caches the selected rows
(``HCM_OOLONG_CACHE``, default ``~/.cache/hcm/oolong``).

Scoring: ``parse`` and ``score`` port ``synth_attempt_answer_parse`` and
``synth_process_response`` from the OOLONG repository (github.com/abertsch72/oolong at
OOLONG_COMMIT, src/eval/eval_helpers.py): exact match on the parsed answer, the
"more/less common, same frequency" wordings, and partial credit 0.75 ** |gold - answer|
for numeric answers (design doc: an answer off by one scores 0.75).
"""

from __future__ import annotations

import ast
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = "oolongbench/oolong-synth"
REVISION = "81d2f8d9349f6ff329d695f9be494051e9f05cb9"
OOLONG_COMMIT = "0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c"
SHARDS = {"validation": 9, "test": 41}
COLUMNS = [
    "id",
    "context_len",
    "dataset",
    "context_window_text",
    "question",
    "task",
    "answer",
    "answer_type",
    "context_window_id",
]


def cache_dir() -> Path:
    return Path(os.environ.get("HCM_OOLONG_CACHE") or Path.home() / ".cache" / "hcm" / "oolong")


def _cache_path(split: str, dataset: str, context_len: int) -> Path:
    return cache_dir() / REVISION[:12] / f"{split}-{dataset}-{context_len}.jsonl"


def load_rows(split: str, dataset: str, context_len: int) -> list[dict[str, Any]]:
    """Every row of ``split`` with this source dataset and context length, sorted by ``id``."""
    path = _cache_path(split, dataset, context_len)
    if path.exists():
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import HfFileSystem  # noqa: PLC0415

    fs = HfFileSystem()
    n = SHARDS[split]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        name = f"datasets/{REPO}@{REVISION}/data/{split}-{i:05d}-of-{n:05d}.parquet"
        with fs.open(name, "rb") as f:
            pf = pq.ParquetFile(f)
            md = pf.metadata
            cols = [md.schema.column(j).name for j in range(md.num_columns)]
            c_len, c_ds = cols.index("context_len"), cols.index("dataset")
            for g in range(md.num_row_groups):
                s_len = md.row_group(g).column(c_len).statistics
                s_ds = md.row_group(g).column(c_ds).statistics
                if not (s_len.min <= context_len <= s_len.max and s_ds.min <= dataset <= s_ds.max):
                    continue
                table = pf.read_row_group(g, columns=COLUMNS)
                rows += [
                    r
                    for r in table.to_pylist()
                    if r["context_len"] == context_len and r["dataset"] == dataset
                ]
    rows.sort(key=lambda r: r["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return rows


def request(row: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    """The root's input for one OOLONG question: the context window as the sandbox's
    ``context``, OOLONG's own question (with its answer-format line) as the task."""
    return {"context": row["context_window_text"], "question": row["question"], "options": options}


#: The answer formats OOLONG's questions ask for ("Give your final answer in the form
#: 'Label: answer'"), which its parser keys on.
ANSWER_PREFIXES = ("Label:", "Answer:", "User:", "Date:")


def answer_line(output: str) -> str:
    """The line of a reply that holds its answer: the last line with one of OOLONG's
    answer prefixes (markdown bold removed), or the whole reply when none has one.

    OOLONG's parser takes the text after the LAST colon, so an answer followed by an
    explanation with colons of its own scores 0 even when the answer is right. Scoring
    the answer line keeps the parser unchanged and treats every condition the same.
    """
    lines = [line.replace("**", "").strip(" -*\t") for line in str(output).splitlines()]
    with_prefix = [line for line in lines if any(p in line for p in ANSWER_PREFIXES)]
    return with_prefix[-1] if with_prefix else str(output)


def parse(answer: str) -> tuple[str, str]:
    """synth_attempt_answer_parse (eval_helpers.py), unchanged: (candidate, confidence)."""
    parse_confidence = "low"
    if ":" not in answer:
        if len(answer) < 20:
            return answer, parse_confidence
        return answer.split()[-1], parse_confidence
    candidate = answer.split(":")[-1].strip()
    candidate = candidate.replace("*", "").replace("[", "").replace("]", "")
    parse_confidence = "med"
    if "User:" in answer or "Answer:" in answer or "Date:" in answer or "Label" in answer:
        parse_confidence = "high"
    if len(candidate) < 20:
        parse_confidence = "vhigh"
    elif "more common" in candidate:
        candidate = "more common"
    elif "less common" in candidate:
        candidate = "less common"
    elif "same frequency" in candidate:
        candidate = "same frequency"
    return candidate, parse_confidence


def score(answer_field: str, answer_type: str, output: str) -> tuple[float, str, str]:
    """synth_process_response's score (eval_helpers.py): (score, parsed, confidence)."""
    import dateutil.parser  # noqa: PLC0415

    gold = (
        ast.literal_eval(answer_field)[0]
        if "datetime" not in answer_field
        else datetime.strptime(answer_field, "[datetime.date(%Y, %m, %d)]")
    )
    trimmed: Any
    trimmed, confidence = parse(output)
    result: float = 0
    if str(trimmed) == str(gold):
        result = 1
    elif str(trimmed) in ["more common", "less common", "same frequency"]:
        if str(trimmed) in str(gold):
            result = 1
    elif answer_type == "ANSWER_TYPE.NUMERIC":
        try:
            trimmed = int(trimmed)
            result = 0.75 ** abs(int(gold) - trimmed)
        except Exception:  # noqa: BLE001 - as upstream: an unparsable number scores 0
            confidence = "low"
    elif answer_type == "ANSWER_TYPE.DATE":
        try:
            trimmed = dateutil.parser.parse(trimmed)
            result = float(trimmed == gold)
        except Exception:  # noqa: BLE001
            confidence = "low"
    return float(result), str(trimmed), confidence
