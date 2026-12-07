"""Call any agent (sync or async callable) and normalize what it returns."""

from __future__ import annotations

import asyncio
import inspect
import time
from typing import Any, Awaitable, Callable, Union

from .tracing import Trace, _current
from .types import AgentResult, Task

# An agent is any callable taking the task input. It may return:
#   - an AgentResult (full control over steps/usage), or
#   - anything else, treated as the final output; steps/usage come from the trace.
Agent = Callable[[Any], Union[Any, Awaitable[Any]]]


async def run_agent(agent: Agent, task: Task, *, timeout: float | None = None) -> AgentResult:
    trace = Trace()
    token = _current.set(trace)
    t0 = time.perf_counter()
    try:
        if inspect.iscoroutinefunction(agent) or inspect.iscoroutinefunction(
            getattr(agent, "__call__", None)
        ):
            coro = agent(task.input)
        else:
            # to_thread copies the current context, so the trace is visible there too.
            coro = asyncio.to_thread(agent, task.input)
        raw = await asyncio.wait_for(coro, timeout)
        if inspect.isawaitable(raw):
            raw = await asyncio.wait_for(raw, timeout)
        result = _normalize(raw, trace)
    except asyncio.TimeoutError:
        result = AgentResult(steps=list(trace.steps), usage=trace.usage,
                             error=f"timeout after {timeout}s")
    except Exception as e:  # the agent crashing is a result, not a harness failure
        result = AgentResult(steps=list(trace.steps), usage=trace.usage, error=repr(e))
    finally:
        _current.reset(token)
    if result.latency_s is None:
        result.latency_s = time.perf_counter() - t0
    return result


def _normalize(raw: Any, trace: Trace) -> AgentResult:
    if isinstance(raw, AgentResult):
        if not raw.steps:
            raw.steps = list(trace.steps)
        if raw.usage.total_tokens == 0 and raw.usage.cost_usd == 0 and raw.usage.turns == 0:
            raw.usage = trace.usage
        return raw
    return AgentResult(output=raw, steps=list(trace.steps), usage=trace.usage)
