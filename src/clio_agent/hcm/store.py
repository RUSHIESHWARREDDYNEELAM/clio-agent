"""Where one HCM run lives in CLIO Core.

Records sit under the ``hcm`` namespace, one CTE tag per kind (``hcm/data``,
``hcm/result``, ...), named ``<run_id>/<agent path>`` (for example
``r123/root/c0``). A pointer handed to a parent is ``<kind>:<name>``, and
``load(pointer)`` reads that record in full.
"""

from __future__ import annotations

import threading
from typing import Any

NAMESPACE = "hcm"
KINDS = ("input", "data", "transcript", "result", "summary")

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
