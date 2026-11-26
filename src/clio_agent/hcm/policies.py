"""What a child sends back to its parent (design doc: "Context policies").

Every policy carries the child's final answer; the policy decides what comes with it.
The child's whole transcript is always stored in CLIO Core (kind ``transcript``), so
the three differ only in what lands in the parent's sandbox with the answer:

* **P1 Full history**: the child's whole transcript, as ``history``.
* **P2 Summary**: a summary of the transcript, as ``summary``, written by a separate
  model call (``summary_model``, maybe a cheaper one) with no length limit.
* **P3 Retrieval**: a ``pointer`` into CLIO Core; the parent calls
  ``load(pointer)`` to read the transcript whenever it needs the details.

The result lands in the parent's sandbox as a Python value, not in its context: the
parent's model sees only what its own code prints of it.
"""

from __future__ import annotations

from clio_agent.hcm import store

P1, P2, P3 = "P1", "P2", "P3"
POLICIES = (P1, P2, P3)

#: The line the parent's instructions add to ``rlm_query`` under each policy.
RESULT_FIELDS = {
    P1: 'Each result also has "history": the child\'s whole transcript.',
    P2: 'Each result also has "summary": a summary of what the child did to get its answer.',
    P3: (
        'Each result also has "pointer": `load(pointer)` -> str reads the child\'s whole '
        "transcript when you need the details."
    ),
}

#: P2's separate model call (design doc: what the child did to get the final result,
#: the model calls and everything the model did; no length limit).
SUMMARY_REQUEST = (
    "Below is the transcript of an agent: its task, the code it ran and what each step "
    "printed, the model calls its code made, and its final answer. Summarize what the "
    "agent did to get its final answer: the steps it took, the model calls it made and "
    "what they returned, and where the answer came from.\n\n"
)


def checked(policy: str) -> str:
    """The policy name, upper-cased. There is no default: a run must choose one."""
    name = str(policy or "").strip().upper()
    if not name:
        raise ValueError(
            "the hcm flow needs a context policy: set the option policy to P1 (full "
            "history), P2 (summary) or P3 (pointer into CLIO Core)"
        )
    if name not in POLICIES:
        raise ValueError(f"policy must be one of {', '.join(POLICIES)}, not {policy!r}")
    return name


def summary_prompt(transcript: str) -> str:
    return SUMMARY_REQUEST + transcript


def returned_with_answer(policy: str, run_id: str, child_path: str) -> dict[str, str]:
    """What comes back with a finished child's answer, read from CLIO Core."""
    policy = checked(policy)
    if policy == P1:
        return {"history": store.load(store.pointer("transcript", run_id, child_path), run_id)}
    if policy == P2:
        return {"summary": store.load(store.pointer("summary", run_id, child_path), run_id)}
    return {"pointer": store.pointer("transcript", run_id, child_path)}
