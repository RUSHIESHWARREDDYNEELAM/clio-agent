"""The ``hcm_direct`` flow: the normal agent HCM is compared with (design doc,
"Evaluation": "a normal agent given the same prompt").

One model call with the whole prompt in its context window: no sandbox, no children,
no tools. It takes the same input as the ``hcm`` flow (``{"context", "question"}`` or
plain text), on the same model, so the comparison differs only in HCM itself.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
from typing import Any

from clio_agent.hcm import split, store
from clio_agent.hcm.agent import plain_call
from clio_agent.sdk import Flow


class HCMDirect(Flow):
    """A normal agent: the whole prompt in one model call, for comparison with HCM."""

    id = "hcm_direct"
    description = (
        "Baseline for HCM: answer with one model call that sees the whole prompt "
        "(no sandbox, no child agents)."
    )
    shape = """railroad-beta
hcm_direct = sequence(terminal("whole prompt"), terminal("answer"));"""

    async def forward(self, task: Any, ctx: Any) -> Any:
        text = task if isinstance(task, str) else json.dumps(task, ensure_ascii=False)
        run_id = str(ctx.run_id)
        given = split.root_request(text)
        prompt = f"{given['context']}\n{given['question']}" if given is not None else text
        store.put("input", run_id, "root", text)
        answer, model = await asyncio.to_thread(
            contextvars.copy_context().run,
            lambda: plain_call(prompt, scope=f"hcm/{run_id}/direct"),
        )
        store.put("result", run_id, "root", answer)
        return {"answer": answer, "model": model}
