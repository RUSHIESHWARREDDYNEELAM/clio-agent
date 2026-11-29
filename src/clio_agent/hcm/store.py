"""Where one HCM run lives in CLIO Core.

Records sit under the ``hcm`` namespace, one CTE tag per kind (``hcm/data``,
``hcm/result``, ...), named ``<run_id>/<agent path>`` (for example
``r123/root/c0``). A pointer handed to a parent is ``<kind>:<name>``, and
``load(pointer)`` reads that record in full.
"""

from __future__ import annotations

import json
import threading
from typing import Any

NAMESPACE = "hcm"
KINDS = ("input", "data", "transcript", "result", "summary", "session", "child_task", "progress")

_lock = threading.Lock()
_store: Any = None


def store() -> Any:
    """The process's ``ClioCoreStore`` for HCM records (attaches to the running runtime)."""
    global _store
    with _lock:
        if _store is None:
            from clio_agent.arc.storage import ClioCoreStore  # noqa: PLC0415

            _store = ClioCoreStore(namespace=NAMESPACE, kinds=KINDS)
        return _store


def pointer(kind: str, run_id: str, path: str) -> str:
    return f"{kind}:{run_id}/{path}"


def put(kind: str, run_id: str, path: str, text: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown HCM record kind {kind!r}")
    store().put(kind, f"{run_id}/{path}", text.encode("utf-8"))
    return pointer(kind, run_id, path)


def load(ref: str, run_id: str) -> str:
    """Read one record in full; only records of this run may be read."""
    kind, sep, name = str(ref).partition(":")
    if not sep or kind not in KINDS or not name.startswith(f"{run_id}/"):
        raise KeyError(f"not a pointer in this run: {ref!r}")
    data = store().get(kind, name)
    if data is None:
        raise KeyError(f"nothing stored at {ref!r}")
    return data.decode("utf-8")


def session_record(session: str) -> dict[str, Any] | None:
    """A conversation's HCM run: {"run": run id, "ended": bool}, or None for none.

    A record written before runs were marked as ended (plain run id) counts as ended:
    that conversation's run is over, whatever brings it back.
    """
    if not session:
        return None
    data = store().get("session", session)
    if not data:
        return None
    text = data.decode("utf-8")
    try:
        record = json.loads(text)
    except ValueError:
        record = None
    if not isinstance(record, dict):
        return {"run": text, "ended": True}
    return {"run": str(record.get("run", "")), "ended": bool(record.get("ended", True))}


def may_run(session: str, run_id: str) -> tuple[bool, str]:
    """Whether this turn may run HCM in this conversation, and why not.

    Once per conversation: only the run the conversation started, and only while it has
    not ended (CLIO may re-attach a run in progress). A later turn, a different run, or
    the same run coming back after it finished or was stopped, is refused.
    """
    record = session_record(session)
    if record is None:
        return True, ""
    if record["run"] != run_id:
        return False, f"this conversation already ran HCM run {record['run']}"
    if record["ended"]:
        return False, f"HCM run {run_id} of this conversation has already ended"
    return True, ""


def start_session(session: str, run_id: str) -> None:
    """Record that this conversation runs HCM run ``run_id`` (not ended yet)."""
    if session:
        store().put("session", session, json.dumps({"run": run_id, "ended": False}).encode())


def end_session(session: str, run_id: str) -> None:
    """Record that the conversation's run ended (finished, failed or stopped)."""
    if session:
        store().put("session", session, json.dumps({"run": run_id, "ended": True}).encode())


def child_task_key(question: str, text: str, chunk_chars: int) -> str:
    """One key per question, input and chunk size: every policy run of the same
    question gets the same child task (only the policy differs between them)."""
    import hashlib  # noqa: PLC0415

    digest = hashlib.sha256()
    for part in (question, "\x00", text, "\x00", str(chunk_chars)):
        digest.update(part.encode("utf-8"))
    return digest.hexdigest()


def saved_child_task(key: str) -> str:
    """The child task already written for this question, or "" (a task saved inside
    the writer's ``submit`` text, as earlier runs saved it, comes back without it)."""
    from clio_agent.hcm.agent import unwrapped_answer  # noqa: PLC0415

    data = store().get("child_task", key)
    return unwrapped_answer(data.decode("utf-8")) if data else ""


def save_child_task(key: str, task: str) -> None:
    store().put("child_task", key, task.encode("utf-8"))


def put_progress(run_id: str, path: str, progress: dict[str, Any]) -> None:
    """An agent's latest progress: its last step's output and the model calls running."""
    store().put("progress", f"{run_id}/{path}", json.dumps(progress, ensure_ascii=False).encode())


def progress(run_id: str, path: str) -> dict[str, Any]:
    data = store().get("progress", f"{run_id}/{path}")
    if not data:
        return {}
    try:
        value = json.loads(data.decode("utf-8"))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}
