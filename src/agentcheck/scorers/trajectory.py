"""Scorers on how the agent got there: which tools, with what args, in what order."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable, Literal

from ..types import AgentResult, Score, Task
from .base import scorer


def tool_called(name: str, *, min_times: int = 1, max_times: int | None = None,
                _label: str = "tool_called"):
    label = f"{_label}:{name}"

    @scorer(name=label)
    def _s(task: Task, result: AgentResult) -> Score:
        n = result.tool_names.count(name)
        ok = n >= min_times and (max_times is None or n <= max_times)
        bounds = f">= {min_times}" + (f" and <= {max_times}" if max_times is not None else "")
        return Score(label, float(ok), ok,
                     "" if ok else f"called {n} times, wanted {bounds}")

    return _s


def tool_not_called(name: str):
    return tool_called(name, min_times=0, max_times=0, _label="tool_not_called")


def _lcs(a: list[str], b: list[str]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def tool_sequence(expected: list[str] | None = None,
                  mode: Literal["exact", "subsequence", "prefix", "unordered"] = "subsequence"):
    """Compare the agent's tool-call names with an expected sequence.

    - exact: identical sequence
    - subsequence: expected tools appear in order (other calls may come between)
    - prefix: the trajectory starts with the expected tools
    - unordered: every expected call appears, in any order (counts matter)

    ``value`` gives partial credit; ``expected`` defaults to task.metadata["tool_sequence"].
    """

    @scorer(name=f"tool_sequence:{mode}")
    def _s(task: Task, result: AgentResult) -> Score:
        exp = list(expected if expected is not None
                   else task.metadata.get("tool_sequence", []))
        got = result.tool_names
        if mode == "exact":
            ok = got == exp
            value = _lcs(exp, got) / max(len(exp), len(got), 1)
        elif mode == "prefix":
            ok = got[: len(exp)] == exp
            value = float(ok)
        elif mode == "unordered":
            missing = Counter(exp) - Counter(got)
            ok = not missing
            value = 1 - sum(missing.values()) / len(exp) if exp else 1.0
        else:
            n = _lcs(exp, got)
            ok = n == len(exp)
            value = n / len(exp) if exp else 1.0
        return Score(f"tool_sequence:{mode}", value, ok,
                     "" if ok else f"expected {exp}, got {got}")

    return _s


def _args_match(actual: dict, expected: dict) -> bool:
    for k, v in expected.items():
        if k not in actual:
            return False
        a = actual[k]
        if isinstance(v, dict) and isinstance(a, dict):
            if not _args_match(a, v):
                return False
        elif a != v and json.dumps(a, sort_keys=True, default=str) != json.dumps(
            v, sort_keys=True, default=str
        ):
            return False
    return True


def tool_args(name: str, expected: dict[str, Any] | Callable[[dict], bool]):
    """At least one call to ``name`` has args matching ``expected``.

    ``expected`` is either a dict (subset match, nested dicts allowed) or a predicate.
    """

    @scorer(name=f"tool_args:{name}")
    def _s(task: Task, result: AgentResult) -> Score:
        calls = [c for c in result.tool_calls if c.name == name]
        if not calls:
            return Score(f"tool_args:{name}", 0.0, False, f"{name} was never called")
        check = expected if callable(expected) else (lambda a: _args_match(a, expected))
        ok = any(check(c.args) for c in calls)
        return Score(f"tool_args:{name}", float(ok), ok,
                     "" if ok else f"no call matched; saw {[c.args for c in calls]}")

    return _s


def max_tool_calls(n: int):
    @scorer(name="max_tool_calls")
    def _s(task: Task, result: AgentResult) -> Score:
        got = len(result.tool_calls)
        ok = got <= n
        return Score("max_tool_calls", 1.0 if ok else n / got, ok,
                     "" if ok else f"{got} tool calls > {n}")

    return _s


def no_tool_errors():
    @scorer(name="no_tool_errors")
    def _s(task: Task, result: AgentResult) -> Score:
        errs = [c for c in result.tool_calls if c.error]
        ok = not errs
        return Score("no_tool_errors", float(ok), ok,
                     "" if ok else "; ".join(f"{c.name}: {c.error}" for c in errs))

    return _s


def no_repeated_calls(max_repeats: int = 1):
    """Catch loops: the same tool with identical args called more than ``max_repeats`` times."""

    @scorer(name="no_repeated_calls")
    def _s(task: Task, result: AgentResult) -> Score:
        keys = Counter(
            (c.name, json.dumps(c.args, sort_keys=True, default=str)) for c in result.tool_calls
        )
        loops = {k[0]: v for k, v in keys.items() if v > max_repeats}
        ok = not loops
        return Score("no_repeated_calls", float(ok), ok,
                     "" if ok else f"repeated identical calls: {loops}")

    return _s
