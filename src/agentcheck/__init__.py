"""agentcheck: framework-agnostic evals for AI agents.

Score final outputs, tool-use trajectories, cost/latency budgets, and safety,
over repeated trials, with pass@k and pass^k.
"""

from . import scorers
from .agent import Agent, run_agent
from .dataset import load_tasks
from .report import Report, TrialResult, pass_at_k, pass_hat_k
from .runner import Suite, aevaluate, evaluate
from .scorers import scorer
from .tracing import current_trace, record_message, record_tool_call, record_usage, tool
from .types import AgentResult, Message, Score, Task, ToolCall, Usage

__version__ = "0.1.0"

__all__ = [
    "scorers", "scorer",
    "Agent", "run_agent", "load_tasks",
    "Report", "TrialResult", "pass_at_k", "pass_hat_k",
    "Suite", "aevaluate", "evaluate",
    "current_trace", "record_message", "record_tool_call", "record_usage", "tool",
    "AgentResult", "Message", "Score", "Task", "ToolCall", "Usage",
]
