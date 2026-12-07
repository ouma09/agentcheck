"""Record what an agent does while it runs, without changing its return type.

Inside an eval run, every agent call gets its own ``Trace`` (held in a ContextVar,
so concurrent tasks never mix). Agents record into it with the module-level helpers
or the ``@tool`` decorator. Outside an eval run these helpers are no-ops, so the
instrumentation can stay in production code.
"""

from __future__ import annotations

import functools
import inspect
import time
from contextvars import ContextVar
from typing import Any, Callable, TypeVar

from .types import Message, Step, ToolCall, Usage

F = TypeVar("F", bound=Callable[..., Any])


class Trace:
    def __init__(self) -> None:
        self.steps: list[Step] = []
        self.usage = Usage()

    def tool_call(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        result: Any = None,
        error: str | None = None,
        duration_s: float | None = None,
    ) -> None:
        self.steps.append(ToolCall(name, dict(args or {}), result, error, duration_s))

    def message(self, role: str, content: str) -> None:
        self.steps.append(Message(role, content))

    def add_usage(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        turns: int = 0,
    ) -> None:
        self.usage = self.usage + Usage(input_tokens, output_tokens, cost_usd, turns)


_current: ContextVar[Trace | None] = ContextVar("agentcheck_trace", default=None)


def current_trace() -> Trace | None:
    return _current.get()


def record_tool_call(name: str, args: dict[str, Any] | None = None, result: Any = None,
                     error: str | None = None, duration_s: float | None = None) -> None:
    if (t := _current.get()) is not None:
        t.tool_call(name, args, result, error, duration_s)


def record_message(role: str, content: str) -> None:
    if (t := _current.get()) is not None:
        t.message(role, content)


def record_usage(input_tokens: int = 0, output_tokens: int = 0,
                 cost_usd: float = 0.0, turns: int = 0) -> None:
    if (t := _current.get()) is not None:
        t.add_usage(input_tokens, output_tokens, cost_usd, turns)


def tool(fn: F | None = None, *, name: str | None = None) -> Any:
    """Decorator: record every call of a (sync or async) tool function in the trace."""

    def wrap(f: F) -> F:
        tool_name = name or f.__name__
        sig = inspect.signature(f)

        def bound_args(args: tuple, kwargs: dict) -> dict[str, Any]:
            try:
                b = sig.bind(*args, **kwargs)
                b.apply_defaults()
                return dict(b.arguments)
            except TypeError:
                return {"args": list(args), **kwargs}

        if inspect.iscoroutinefunction(f):
            @functools.wraps(f)
            async def awrapper(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter()
                try:
                    out = await f(*args, **kwargs)
                except Exception as e:
                    record_tool_call(tool_name, bound_args(args, kwargs), None, repr(e),
                                     time.perf_counter() - t0)
                    raise
                record_tool_call(tool_name, bound_args(args, kwargs), out, None,
                                 time.perf_counter() - t0)
                return out

            return awrapper  # type: ignore[return-value]

        @functools.wraps(f)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            try:
                out = f(*args, **kwargs)
            except Exception as e:
                record_tool_call(tool_name, bound_args(args, kwargs), None, repr(e),
                                 time.perf_counter() - t0)
                raise
            record_tool_call(tool_name, bound_args(args, kwargs), out, None,
                             time.perf_counter() - t0)
            return out

        return wrapper  # type: ignore[return-value]

    return wrap(fn) if fn is not None else wrap
