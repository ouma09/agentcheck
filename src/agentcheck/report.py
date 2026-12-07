"""Aggregate trial results into a report: pass rates, pass@k / pass^k, per-scorer,
per-tag, cost and latency, failures, and comparison against a baseline."""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from math import comb
from pathlib import Path
from typing import Any

from .types import AgentResult, Score, Task, _jsonable


@dataclass
class TrialResult:
    task: Task
    trial: int
    result: AgentResult
    scores: list[Score]

    @property
    def passed(self) -> bool:
        return self.result.error is None and all(s.passed for s in self.scores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task.id,
            "trial": self.trial,
            "tags": self.task.tags,
            "input": _jsonable(self.task.input),
            "expected": _jsonable(self.task.expected),
            "passed": self.passed,
            "scores": [{"name": s.name, "value": s.value, "passed": s.passed,
                        "reason": s.reason} for s in self.scores],
            "result": self.result.to_dict(),
        }


def pass_at_k(n: int, c: int, k: int) -> float:
    """P(at least one of k sampled trials passes). Unbiased estimator (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """P(all k sampled trials pass): a reliability measure for agents."""
    return comb(c, k) / comb(n, k) if k <= n else 0.0


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    i = (len(xs) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


@dataclass
class Report:
    name: str
    trials: list[TrialResult]
    n_trials: int = 1
    started_at: float = 0.0
    finished_at: float = 0.0
    _summary: dict[str, Any] | None = field(default=None, repr=False)

    # ---------- aggregation ----------
    def by_task(self) -> dict[str, list[TrialResult]]:
        out: dict[str, list[TrialResult]] = defaultdict(list)
        for t in self.trials:
            out[t.task.id].append(t)
        return dict(out)

    @property
    def pass_rate(self) -> float:
        return sum(t.passed for t in self.trials) / len(self.trials) if self.trials else 0.0

    def summary(self) -> dict[str, Any]:
        if self._summary is not None:
            return self._summary
        tasks = self.by_task()
        k = self.n_trials
        per_task = {tid: (len(ts), sum(t.passed for t in ts)) for tid, ts in tasks.items()}

        scorer_vals: dict[str, list[Score]] = defaultdict(list)
        for t in self.trials:
            for s in t.scores:
                scorer_vals[s.name].append(s)

        tag_vals: dict[str, list[bool]] = defaultdict(list)
        for t in self.trials:
            for tag in t.task.tags or ["(untagged)"]:
                tag_vals[tag].append(t.passed)

        lat = [t.result.latency_s for t in self.trials if t.result.latency_s is not None]
        cost = [t.result.usage.cost_usd for t in self.trials]
        toks = [t.result.usage.total_tokens for t in self.trials]
        turns = [t.result.usage.turns for t in self.trials]
        steps = [len(t.result.tool_calls) for t in self.trials]

        self._summary = {
            "name": self.name,
            "tasks": len(tasks),
            "trials_per_task": k,
            "pass_rate": self.pass_rate,
            f"pass@{k}": statistics.fmean(pass_at_k(n, c, k) for n, c in per_task.values())
            if per_task else 0.0,
            f"pass^{k}": statistics.fmean(pass_hat_k(n, c, k) for n, c in per_task.values())
            if per_task else 0.0,
            "errors": sum(t.result.error is not None for t in self.trials),
            "scorers": {
                name: {"mean": statistics.fmean(s.value for s in ss),
                       "pass_rate": sum(s.passed for s in ss) / len(ss)}
                for name, ss in sorted(scorer_vals.items())
            },
            "tags": {tag: sum(v) / len(v) for tag, v in sorted(tag_vals.items())},
            "cost_usd": {"total": sum(cost), "mean": statistics.fmean(cost) if cost else 0.0},
            "latency_s": {"mean": statistics.fmean(lat) if lat else 0.0,
                          "p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95)},
            "tokens_mean": statistics.fmean(toks) if toks else 0.0,
            "turns_mean": statistics.fmean(turns) if turns else 0.0,
            "tool_calls_mean": statistics.fmean(steps) if steps else 0.0,
            "wall_time_s": self.finished_at - self.started_at,
        }
        return self._summary

    def failures(self) -> list[TrialResult]:
        return [t for t in self.trials if not t.passed]

    # ---------- comparison ----------
    def compare(self, baseline: "Report") -> dict[str, Any]:
        """Per-task pass-rate change vs a baseline run: regressions and fixes."""
        def rates(r: Report) -> dict[str, float]:
            return {tid: sum(t.passed for t in ts) / len(ts) for tid, ts in r.by_task().items()}

        now, before = rates(self), rates(baseline)
        common = sorted(set(now) & set(before))
        return {
            "pass_rate_delta": self.pass_rate - baseline.pass_rate,
            "regressions": [(t, before[t], now[t]) for t in common if now[t] < before[t]],
            "fixes": [(t, before[t], now[t]) for t in common if now[t] > before[t]],
            "new_tasks": sorted(set(now) - set(before)),
            "removed_tasks": sorted(set(before) - set(now)),
        }

    # ---------- output ----------
    def to_dict(self) -> dict[str, Any]:
        return {"summary": self.summary(), "trials": [t.to_dict() for t in self.trials]}

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        return p

    def save_html(self, path: str | Path,
                  baseline: "Report | dict[str, Any] | str | Path | None" = None) -> Path:
        """Write a self-contained, interactive HTML report.

        ``baseline`` may be another Report, its ``to_dict()``, or a saved JSON path.
        """
        from .html import write_html

        if isinstance(baseline, Report):
            baseline = baseline.to_dict()
        elif isinstance(baseline, (str, Path)):
            baseline = json.loads(Path(baseline).read_text(encoding="utf-8"))
        return write_html(self.to_dict(), path, baseline)

    def format(self, max_failures: int = 10) -> str:
        s = self.summary()
        k = self.n_trials
        lines = [
            f"== {s['name']} ==",
            f"tasks: {s['tasks']}   trials/task: {k}   errors: {s['errors']}",
            f"pass rate: {s['pass_rate']:.1%}" + (
                f"   pass@{k}: {s[f'pass@{k}']:.1%}   pass^{k}: {s[f'pass^{k}']:.1%}"
                if k > 1 else ""),
            f"cost: ${s['cost_usd']['total']:.4f} total, ${s['cost_usd']['mean']:.4f}/trial   "
            f"latency: p50 {s['latency_s']['p50']:.2f}s, p95 {s['latency_s']['p95']:.2f}s",
            f"tokens/trial: {s['tokens_mean']:.0f}   turns/trial: {s['turns_mean']:.1f}   "
            f"tool calls/trial: {s['tool_calls_mean']:.1f}",
            "",
            "scorers:",
        ]
        width = max((len(n) for n in s["scorers"]), default=10)
        for name, v in s["scorers"].items():
            lines.append(f"  {name:<{width}}  pass {v['pass_rate']:6.1%}   mean {v['mean']:.3f}")
        if len(s["tags"]) > 1 or "(untagged)" not in s["tags"]:
            lines += ["", "by tag:"]
            for tag, rate in s["tags"].items():
                lines.append(f"  {tag:<{width}}  pass {rate:6.1%}")
        fails = self.failures()
        if fails:
            lines += ["", f"failures ({len(fails)}):"]
            for t in fails[:max_failures]:
                why = t.result.error or "; ".join(
                    f"{x.name}: {x.reason or 'failed'}" for x in t.scores if not x.passed)
                lines.append(f"  - {t.task.id} [trial {t.trial}] {why}")
            if len(fails) > max_failures:
                lines.append(f"  ... and {len(fails) - max_failures} more")
        return "\n".join(lines)

    def print(self, **kw: Any) -> None:
        print(self.format(**kw))

    def __str__(self) -> str:
        return self.format()
