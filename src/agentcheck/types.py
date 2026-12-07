"""Core data types shared across agentcheck."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Union


@dataclass
class ToolCall:
    """One tool invocation made by the agent."""

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    error: str | None = None
    duration_s: float | None = None


@dataclass
class Message:
    """A message in the agent's trajectory (assistant text, user turn, etc.)."""

    role: str
    content: str


Step = Union[ToolCall, Message]


@dataclass
class Usage:
    """Resource usage for one agent run."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    turns: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost_usd + other.cost_usd,
            self.turns + other.turns,
        )


@dataclass
class AgentResult:
    """Everything an agent produced for one task: final output plus how it got there."""

    output: Any = None
    steps: list[Step] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    latency_s: float | None = None
    error: str | None = None

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [s for s in self.steps if isinstance(s, ToolCall)]

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return {
            "output": _jsonable(self.output),
            "steps": [
                {"type": "tool_call", **_jsonable(asdict(s))}
                if isinstance(s, ToolCall)
                else {"type": "message", **asdict(s)}
                for s in self.steps
            ],
            "usage": asdict(self.usage),
            "latency_s": self.latency_s,
            "error": self.error,
        }


@dataclass
class Task:
    """One eval case.

    ``input`` is passed to the agent. ``expected`` is used by scorers that need a
    reference answer. ``metadata`` carries scorer-specific data (secrets, canaries,
    should_refuse, ...). ``scorers`` are extra scorers that apply only to this task.
    """

    id: str
    input: Any
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    scorers: list[Any] = field(default_factory=list, repr=False, compare=False)

    @classmethod
    def from_dict(cls, d: dict[str, Any], *, default_id: str | None = None) -> "Task":
        known = {"id", "input", "expected", "tags", "metadata"}
        extra = {k: v for k, v in d.items() if k not in known}
        metadata = {**extra, **d.get("metadata", {})}
        if "input" not in d:
            raise ValueError(f"task {d.get('id', default_id)!r} has no 'input'")
        return cls(
            id=str(d.get("id", default_id)),
            input=d["input"],
            expected=d.get("expected"),
            tags=list(d.get("tags", [])),
            metadata=metadata,
        )


@dataclass
class Score:
    """The result of one scorer on one trial. ``value`` is in [0, 1]."""

    name: str
    value: float
    passed: bool
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def _jsonable(x: Any) -> Any:
    """Best-effort conversion to something json.dumps accepts."""
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_jsonable(v) for v in x]
    return repr(x)
