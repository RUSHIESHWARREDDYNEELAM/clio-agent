"""Agents whose flow is HCM's, so a session's first message is the flow's input."""

from clio_agent.sdk import Agent


class HcmAgent(Agent):
    """Runs the hcm flow on the session's first message (``{"context", "question",
    "options"}``)."""

    id = "hcm"
    version = "0.1.0"
    name = "HCM"
    role = "a hierarchical context management run"
    flow = "hcm"
    plugins = Agent.plugins + ["hcm"]


class HcmDirectAgent(Agent):
    """The normal agent HCM is compared with: the whole prompt in one model call."""

    id = "hcm-direct"
    version = "0.1.0"
    name = "HCM baseline"
    role = "a normal agent given the whole prompt"
    flow = "hcm_direct"
    plugins = Agent.plugins + ["hcm"]
