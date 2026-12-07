"""Scorer protocol and the @scorer decorator.

A scorer is any object with a ``name`` and ``__call__(task, result)`` that returns
(or awaits to) a Score, a bool, a float in [0, 1], or a ``(value, reason)`` tuple.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Protocol, runtime_checkable

from ..types import AgentResult, Score, Task


@runtime_checkable
class Scorer(Protocol):
    name: str

    def __call__(self, task: Task, result: AgentResult) -> Any: ...


class FunctionScorer:
    def __init__(self, fn: Callable[[Task, AgentResult], Any], name: str,
                 threshold: float = 1.0) -> None:
        self.fn = fn
        self.name = name
        self.threshold = threshold

    def __call__(self, task: Task, result: AgentResult) -> Any:
        return self.fn(task, result)

    def __repr__(self) -> str:
        return f"<scorer {self.name}>"


def scorer(fn: Callable | None = None, *, name: str | None = None,
           threshold: float = 1.0) -> Any:
    """Turn ``fn(task, result)`` into a scorer.

    ``threshold`` decides pass/fail when ``fn`` returns a bare number.
    """

    def wrap(f: Callable) -> FunctionScorer:
        return FunctionScorer(f, name or f.__name__, threshold)

    return wrap(fn) if fn is not None else wrap


def normalize_score(raw: Any, name: str, threshold: float = 1.0) -> Score:
    if isinstance(raw, Score):
        if not raw.name:
            raw.name = name
        return raw
    reason = ""
    if isinstance(raw, tuple):
        raw, reason = raw[0], str(raw[1]) if len(raw) > 1 else ""
    if isinstance(raw, bool):
        return Score(name, 1.0 if raw else 0.0, raw, reason)
    if isinstance(raw, (int, float)):
        v = max(0.0, min(1.0, float(raw)))
        return Score(name, v, v >= threshold, reason)
    raise TypeError(f"scorer {name!r} returned unsupported type {type(raw).__name__}")


async def run_scorer(s: Any, task: Task, result: AgentResult) -> Score:
    name = getattr(s, "name", None) or getattr(s, "__name__", "scorer")
    threshold = getattr(s, "threshold", 1.0)
    try:
        raw = s(task, result)
        if inspect.isawaitable(raw):
            raw = await raw
        return normalize_score(raw, name, threshold)
    except Exception as e:
        return Score(name, 0.0, False, f"scorer error: {e!r}", {"scorer_error": True})


def expected_of(task: Task, explicit: Any, key: str | None = None) -> Any:
    """Explicit argument wins; then task.metadata[key]; then task.expected."""
    if explicit is not None:
        return explicit
    if key is not None and key in task.metadata:
        return task.metadata[key]
    return task.expected
