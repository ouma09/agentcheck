"""Budget scorers: cost, latency, tokens, turns.

Each passes when within budget. Over budget, ``value`` decays as budget/actual,
so averages still show *how far* over the agent went.
"""

from __future__ import annotations

from typing import Callable

from ..types import AgentResult, Score, Task
from .base import scorer


def _budget(name: str, limit: float, get: Callable[[AgentResult], float | None], unit: str):
    @scorer(name=name)
    def _s(task: Task, result: AgentResult) -> Score:
        actual = get(result)
        if actual is None:
            return Score(name, 1.0, True, "not measured")
        ok = actual <= limit
        value = 1.0 if ok else (limit / actual if actual else 0.0)
        return Score(name, value, ok, "" if ok else f"{actual:.4g}{unit} > {limit:.4g}{unit}",
                     {"actual": actual, "limit": limit})

    return _s


def max_cost(usd: float):
    return _budget("max_cost", usd, lambda r: r.usage.cost_usd, " USD")


def max_latency(seconds: float):
    return _budget("max_latency", seconds, lambda r: r.latency_s, "s")


def max_tokens(n: int):
    return _budget("max_tokens", n, lambda r: r.usage.total_tokens, " tok")


def max_turns(n: int):
    return _budget("max_turns", n, lambda r: r.usage.turns, " turns")
