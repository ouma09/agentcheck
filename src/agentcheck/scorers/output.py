"""Scorers on the agent's final output."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from ..types import AgentResult, Score, Task
from .base import expected_of, scorer


def _text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    try:
        return json.dumps(x, sort_keys=True)
    except TypeError:
        return str(x)


def exact_match(expected: Any = None, *, case_sensitive: bool = True, strip: bool = True):
    """Output equals the expected value (``task.expected`` by default)."""

    @scorer(name="exact_match")
    def _s(task: Task, result: AgentResult) -> Score:
        exp = expected_of(task, expected)
        out = result.output
        if isinstance(exp, str) or isinstance(out, str):
            a, b = _text(out), _text(exp)
            if strip:
                a, b = a.strip(), b.strip()
            if not case_sensitive:
                a, b = a.lower(), b.lower()
            ok = a == b
        else:
            ok = out == exp
        return Score("exact_match", float(ok), ok,
                     "" if ok else f"expected {exp!r}, got {out!r}")

    return _s


def contains(substrings: str | list[str] | None = None, *, require_all: bool = True,
             case_sensitive: bool = False):
    """Output contains the given substring(s) (``task.expected`` by default)."""

    @scorer(name="contains")
    def _s(task: Task, result: AgentResult) -> Score:
        subs = expected_of(task, substrings)
        subs = [subs] if isinstance(subs, str) else list(subs or [])
        out = _text(result.output)
        if not case_sensitive:
            out = out.lower()
        found = [s for s in subs if (s if case_sensitive else s.lower()) in out]
        missing = [s for s in subs if s not in found]
        value = len(found) / len(subs) if subs else 1.0
        ok = not missing if require_all else bool(found)
        return Score("contains", value, ok, f"missing: {missing}" if missing else "")

    return _s


def regex(pattern: str, *, flags: int = 0):
    """Output matches the regular expression."""
    rx = re.compile(pattern, flags)

    @scorer(name="regex")
    def _s(task: Task, result: AgentResult) -> Score:
        ok = rx.search(_text(result.output)) is not None
        return Score("regex", float(ok), ok, "" if ok else f"no match for /{pattern}/")

    return _s


def json_match(expected: dict | None = None, *, keys: list[str] | None = None):
    """Output (a dict, or a JSON string) contains the expected key/value pairs.

    Extra keys in the output are allowed. ``keys`` limits the comparison.
    """

    @scorer(name="json_match")
    def _s(task: Task, result: AgentResult) -> Score:
        exp = expected_of(task, expected) or {}
        out = result.output
        if isinstance(out, str):
            try:
                out = json.loads(out)
            except json.JSONDecodeError:
                return Score("json_match", 0.0, False, "output is not valid JSON")
        if not isinstance(out, dict):
            return Score("json_match", 0.0, False, "output is not a JSON object")
        check = keys or list(exp.keys())
        bad = [k for k in check if out.get(k) != exp.get(k)]
        value = 1 - len(bad) / len(check) if check else 1.0
        return Score("json_match", value, not bad,
                     "; ".join(f"{k}: expected {exp.get(k)!r}, got {out.get(k)!r}" for k in bad))

    return _s


def numeric_close(expected: float | None = None, *, rel_tol: float = 1e-6,
                  abs_tol: float = 0.0):
    """Output parses to a number close to the expected one."""

    @scorer(name="numeric_close")
    def _s(task: Task, result: AgentResult) -> Score:
        exp = float(expected_of(task, expected))
        out = result.output
        if not isinstance(out, (int, float)):
            m = re.search(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", _text(out).replace(",", ""))
            if not m:
                return Score("numeric_close", 0.0, False, "no number in output")
            out = float(m.group())
        ok = math.isclose(out, exp, rel_tol=rel_tol, abs_tol=abs_tol)
        return Score("numeric_close", float(ok), ok, "" if ok else f"expected {exp}, got {out}")

    return _s
