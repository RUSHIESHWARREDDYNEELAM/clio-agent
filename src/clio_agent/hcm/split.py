"""How an input is divided among children (design doc: "From parent to child").

Three kinds of input, told apart by shape:

* **text**: a string. The parent gives consecutive 8,000-character chunks, one per
  child, all on level 1: text children do not create children of their own.
* **tree**: a node is a dict whose ``children`` is a list of nodes. Every node is an
  agent that creates one child per child node, depth first, so the agents' depth
  equals the tree's depth. A leaf (no children) goes to one agent that does not
  create children. An internal node's agent reads the node's own content (every
  field except ``children``) itself and combines it with its children's results.
* **graph**: a dict with a ``nodes`` list (each node a dict with an ``id``) and
  optionally ``edges``. Each child gets one node; no node goes to two children.
  The edges stay with the parent, which works out how the nodes relate from the
  children's results.

The helper functions below (``chunks``, ``own_content``, ``child_nodes``,
``graph_nodes``) run inside every agent's sandbox as well as here: their source is
loaded into the sandbox at start (:data:`SANDBOX_HELPERS`), so the sandbox and the
host divide an input the same way.
"""

from __future__ import annotations

import inspect
import json
from typing import Any

#: Characters per text chunk (design doc: 8,000).
CHUNK_CHARS = 8_000

TEXT, TREE_NODE, GRAPH, GRAPH_NODE, OTHER = "text", "tree_node", "graph", "graph_node", "other"


def chunks(text, size=8000):
    """Consecutive pieces of ``text``, ``size`` characters each (the last may be shorter)."""
    text = str(text)
    size = int(size)
    if size <= 0:
        raise ValueError("size must be positive")
    return [text[i : i + size] for i in range(0, len(text), size)]


def own_content(node):
    """A tree node's own content: every field except ``children``."""
    return {key: value for key, value in dict(node).items() if key != "children"}


def child_nodes(node):
    """A tree node's children, in order (empty for a leaf)."""
    return list(dict(node).get("children") or [])


def graph_nodes(graph):
    """A graph's nodes, in order."""
    return list(dict(graph).get("nodes") or [])


#: The helpers' source, run once in every sandbox before the model's first step.
SANDBOX_HELPERS = "\n\n".join(
    inspect.getsource(fn) for fn in (chunks, own_content, child_nodes, graph_nodes)
)


def kind_of(value: Any) -> str:
    """Which kind of input ``value`` is: text, a tree node, a graph or a graph node."""
    if isinstance(value, str):
        return TEXT
    if isinstance(value, dict):
        if isinstance(value.get("children"), list):
            return TREE_NODE
        if isinstance(value.get("nodes"), list):
            return GRAPH
        if "id" in value:
            return GRAPH_NODE
    return OTHER


def size_of(value: Any) -> int:
    """How much data ``value`` is: its length in characters as text (JSON for objects)."""
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def may_create_children(value: Any) -> bool:
    """Whether a CHILD given ``value`` may create children of its own (the root always may).

    Text stays on level 1 and a graph node is one node, so neither does; a tree node
    does unless it is a leaf; a whole graph or other structured data does.
    """
    kind = kind_of(value)
    if kind in (TEXT, GRAPH_NODE):
        return False
    if kind == TREE_NODE:
        return bool(child_nodes(value))
    return True


def parse_root_input(text: str) -> Any:
    """The root's ``context``: a tree or graph given as JSON becomes that object;
    anything else stays the text it is."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return text
    try:
        value = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return text
    return value if kind_of(value) in (TREE_NODE, GRAPH) else text


class ChildRules:
    """The stop rules a parent's ``rlm_query`` checks before it starts a child.

    * shrink rule: a child's data must be strictly smaller than the parent's;
    * no node twice: a graph node already given to a child is not given again.
    """

    def __init__(self, parent_value: Any) -> None:
        self.parent_size = size_of(parent_value)
        self.given_nodes: set[str] = set()

    def check(self, data: Any) -> None:
        """Raise ``ValueError`` (shown to the model) if ``data`` may not go to a child."""
        size = size_of(data)
        if size >= self.parent_size:
            raise ValueError(
                f"shrink rule: a child's data must be smaller than yours ({size:,} >= "
                f"{self.parent_size:,} characters); split it first, or do this part yourself"
            )
        if kind_of(data) == GRAPH_NODE:
            node_id = json.dumps(data.get("id"), sort_keys=True, default=str)
            if node_id in self.given_nodes:
                raise ValueError(
                    f"no node twice: node {data.get('id')!r} was already given to a child"
                )
            self.given_nodes.add(node_id)


def root_request(text: str) -> dict[str, Any] | None:
    """A root input given as ``{"context": str, "question": str, "options": {...}}``
    (how a benchmark hands HCM one question), or ``None`` for any other input."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return None
    try:
        value = json.loads(stripped)
    except (json.JSONDecodeError, ValueError):
        return None
    if (
        isinstance(value, dict)
        and isinstance(value.get("context"), str)
        and isinstance(value.get("question"), str)
        and isinstance(value.get("options", {}), dict)
    ):
        return value
    return None
