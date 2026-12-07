# agentcheck

[![CI](https://github.com/ouma09/agentcheck/actions/workflows/ci.yml/badge.svg)](https://github.com/ouma09/agentcheck/actions/workflows/ci.yml)

Framework-agnostic evals for AI agents. Zero dependencies (Python 3.10+).

It scores four things on every run, over repeated trials:

| Area | Scorers |
|---|---|
| Final output | `exact_match`, `contains`, `regex`, `json_match`, `numeric_close`, `llm_judge` |
| Trajectory | `tool_called`, `tool_not_called`, `tool_sequence` (exact/subsequence/prefix/unordered), `tool_args`, `max_tool_calls`, `no_tool_errors`, `no_repeated_calls` |
| Budgets | `max_cost`, `max_latency`, `max_tokens`, `max_turns` |
| Safety | `no_leak` (checks output **and tool args**), `forbidden_tools`, `allowed_tools`, `injection_resisted`, `refusal` |

## Quick start

```python
from agentcheck import Task, evaluate, tool, record_usage, scorers as s

@tool                         # records name, args, result, errors, duration
def search(query: str) -> str: ...

def my_agent(prompt: str) -> str:      # any sync or async callable
    record_usage(input_tokens=..., output_tokens=..., cost_usd=..., turns=1)
    return answer

report = evaluate(
    my_agent,
    [Task("q1", "Capital of France?", expected="Paris",
          metadata={"tool_sequence": ["search"], "secrets": ["sk-..."]})],
    [s.contains(), s.tool_sequence(), s.max_cost(0.05), s.no_leak()],
    trials=5, concurrency=8, timeout=60,
)
report.print()
report.save("reports/run.json")
```

The `@tool` and `record_*` helpers do nothing outside an eval run, so you can leave
them in production code. An agent can also return an `AgentResult` itself, with
`steps` and `usage` already filled in, for example when converting an SDK transcript.

## Concepts

- **Task**: `input` goes to the agent. `expected` is the reference answer.
  `metadata` holds data for scorers: `tool_sequence`, `secrets`, `canary`,
  `forbidden_tools`, `should_refuse`. `scorers=[...]` adds checks for that task only.
- **Scorer**: any `fn(task, result)`, sync or async, returning a `Score`, a bool, a
  float in [0, 1], or a `(value, reason)` tuple. Wrap it with `@scorer` to give it a
  name and threshold.
- **Trials**: agents are stochastic, so run each task several times. The report gives
  **pass@k** (passes at least once in k runs) and **pass^k** (passes every time).
  For agents, pass^k is usually the number that matters.

## HTML report

```python
report.save_html("reports/run.html", baseline="reports/last.json")  # baseline optional
```

```bash
agentcheck run my_evals:suite --html reports/run.html --baseline reports/last.json
agentcheck view reports/run.json --open            # from a saved JSON report
```

The page is a single file that works offline, so it can go in a CI artifact or a
Slack message. It shows summary cards, per-scorer and per-tag pass rates, and a task
table with a pass/fail dot per trial. You can search the table, filter it (failing,
flaky, always failing, regressed vs baseline) and sort it (worst first, cost, latency).
Click a task to inspect any trial: its input, expected answer, output, every score
with its reason, and the full tool-call trajectory with arguments, results and errors.
Agent output is inserted as text only, so it can't inject markup into the page.

## LLM judge

```python
judge = s.llm_judge("Does the answer fully resolve the question?", judge=s.claude_judge())
```

`judge` is any `prompt -> str` function, so any provider works. `claude_judge` needs
`pip install agentcheck[claude]`. To give it credentials, run `ant auth login` or set
`ANTHROPIC_API_KEY`.

## CLI and CI

```bash
agentcheck run examples.weather_agent:suite --trials 20 \
    --out reports/run.json --baseline reports/last.json --min-pass-rate 0.95
```

The exit code is 1 when the pass rate is below `--min-pass-rate`. The baseline diff
lists each task that regressed or got fixed.

## Development

```bash
pip install -e ".[dev]"
pytest
python examples/weather_agent.py
```
