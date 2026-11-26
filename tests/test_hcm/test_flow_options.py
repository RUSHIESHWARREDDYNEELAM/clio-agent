"""The hcm flow's options as CLIO's flow layer sees them."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import clio_agent

FLOW_FILE = Path(clio_agent.__file__).parent / "plugins/builtin/hcm/ai.iowarp.clio/flows/hcm.py"


def _hcm_flow_class() -> type:
    spec = importlib.util.spec_from_file_location("hcm_flow_under_test", FLOW_FILE)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module.HCM


def test_hcm_max_depth_is_not_also_applied_by_clio_flow_layer() -> None:
    """CLIO counts the root flow as depth 1; HCM's max_depth counts levels below the
    root. Only HCM checks it, so max_depth=1 still lets the root create children."""
    flow = _hcm_flow_class()(max_depth=1, policy="P1")
    assert flow.max_depth == 1  # HCM sees the option
    assert flow.limits()["max_depth"] == 0  # CLIO's flow layer does not apply it


def test_every_limit_defaults_to_zero_on_the_flow() -> None:
    flow = _hcm_flow_class()()
    for name in (
        "max_depth",
        "max_wallclock_s",
        "max_tokens",
        "max_usd",
        "max_llm_calls",
        "max_children",
        "max_fanout",
    ):
        assert getattr(flow, name) == 0, name
