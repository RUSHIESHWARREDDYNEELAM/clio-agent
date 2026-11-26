"""How HCM divides text, trees and graphs, and the rules a child's data must meet."""

from __future__ import annotations

import json

import pytest

from clio_agent.hcm import split
from clio_agent.hcm.prompts import agent_instructions
from clio_agent.hcm.sandbox import Sandbox


def tree(depth: int, fanout: int = 2, name: str = "n") -> dict:
    """A tree ``depth`` levels deep (a leaf is depth 1)."""
    if depth == 1:
        return {"name": name, "text": f"leaf {name}", "children": []}
    return {
        "name": name,
        "text": f"node {name}",
        "children": [tree(depth - 1, fanout, f"{name}.{i}") for i in range(fanout)],
    }


def test_text_is_cut_into_consecutive_8000_character_chunks() -> None:
    assert [len(c) for c in split.chunks("x" * 16_000)] == [8_000, 8_000]
    assert [len(c) for c in split.chunks("x" * 16_001)] == [8_000, 8_000, 1]
    text = "".join(chr(65 + i % 26) for i in range(20_000))
    assert "".join(split.chunks(text)) == text  # nothing lost, nothing repeated
    assert split.chunks("") == []


def test_kinds_and_who_may_create_children() -> None:
    graph = {"nodes": [{"id": 1}, {"id": 2}], "edges": [[1, 2]]}
    assert split.kind_of("abc") == split.TEXT
    assert split.kind_of(tree(2)) == split.TREE_NODE
    assert split.kind_of(graph) == split.GRAPH
    assert split.kind_of({"id": 1}) == split.GRAPH_NODE
    # Text children stay on level 1; graph nodes are one node; leaves stop.
    assert not split.may_create_children("a text chunk")
    assert not split.may_create_children({"id": 1})
    assert not split.may_create_children(tree(1))
    assert split.may_create_children(tree(2))
    assert split.may_create_children(graph)


def test_tree_depth_of_agents_equals_tree_depth() -> None:
    """Walk the tree the way the agents do: each node gives each child node to a child."""

    def agent_depth(node: dict, depth: int = 1) -> int:
        if not split.may_create_children(node):
            return depth  # a leaf goes to one agent that creates no children
        rules = split.ChildRules(node)
        deepest = depth
        for child in split.child_nodes(node):
            rules.check(child)  # every child node passes the shrink rule
            deepest = max(deepest, agent_depth(child, depth + 1))
        return deepest

    for depth in (1, 2, 3, 4):
        assert agent_depth(tree(depth)) == depth


def test_internal_node_keeps_its_own_content() -> None:
    node = tree(2)
    assert split.own_content(node) == {"name": "n", "text": "node n"}
    assert [c["name"] for c in split.child_nodes(node)] == ["n.0", "n.1"]


def test_shrink_rule_refuses_data_as_large_as_the_parent() -> None:
    rules = split.ChildRules("x" * 8_000)
    rules.check("x" * 7_999)
    with pytest.raises(ValueError, match="shrink rule"):
        rules.check("x" * 8_000)  # the same 8,000 characters again would loop
    with pytest.raises(ValueError, match="shrink rule"):
        split.ChildRules(tree(2)).check(tree(2))


def test_no_graph_node_goes_to_two_children() -> None:
    graph = {"nodes": [{"id": i, "label": f"node {i}"} for i in range(3)], "edges": [[0, 1]]}
    rules = split.ChildRules(graph)
    for node in split.graph_nodes(graph):
        rules.check(node)
    with pytest.raises(ValueError, match="no node twice"):
        rules.check({"id": 1, "label": "node 1"})


def test_root_input_given_as_json_becomes_a_tree_or_graph() -> None:
    assert split.parse_root_input(json.dumps(tree(2))) == tree(2)
    graph = {"nodes": [{"id": 1}], "edges": []}
    assert split.parse_root_input(json.dumps(graph)) == graph
    assert split.parse_root_input('{"just": "an object"}') == '{"just": "an object"}'
    assert split.parse_root_input("{ not json") == "{ not json"
    assert split.parse_root_input("plain text") == "plain text"


def test_helpers_work_inside_the_sandbox() -> None:
    sandbox = Sandbox("data", tree(3), {}, prelude=split.SANDBOX_HELPERS)
    try:
        out = sandbox.run_code(
            "print(own_content(data)['name'], [c['name'] for c in child_nodes(data)], "
            "[len(c) for c in chunks('y' * 16001)])"
        )
        assert out == "n ['n.0', 'n.1'] [8000, 8000, 1]"
    finally:
        sandbox.close()


def test_instructions_say_how_each_kind_is_divided() -> None:
    text = agent_instructions("context", can_delegate=True, output_chars=8000, kind=split.TEXT)
    assert "chunks(context, 8000)" in text and "rlm_query(" in text
    small = agent_instructions(
        "context", can_delegate=True, output_chars=8000, kind=split.TEXT, chunk_chars=100
    )
    assert "chunks(context, 100)" in small
    node = agent_instructions("data", can_delegate=True, output_chars=8000, kind=split.TREE_NODE)
    assert "own_content(data)" in node and "child_nodes(data)" in node
    graph = agent_instructions("data", can_delegate=True, output_chars=8000, kind=split.GRAPH)
    assert "no node goes to two" in graph
    leaf = agent_instructions("data", can_delegate=False, output_chars=8000, kind=split.TREE_NODE)
    assert "rlm_query" not in leaf and "How to divide" not in leaf
