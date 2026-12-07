"""Run an agent over a dataset, N trials per task, concurrently, and score every trial."""

from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .agent import Agent, run_agent
from .report import Report, TrialResult
from .scorers.base import run_scorer
from .types import Task


@dataclass
class Suite:
    """A named, reusable bundle of agent + tasks + scorers (what the CLI runs)."""

    agent: Agent
    tasks: Sequence[Task]
    scorers: Sequence[Any] = field(default_factory=list)
    name: str = "eval"
    trials: int = 1
    concurrency: int = 8
    timeout: float | None = None

    def run(self, **overrides: Any) -> Report:
        kw = dict(name=self.name, trials=self.trials, concurrency=self.concurrency,
                  timeout=self.timeout)
        kw.update(overrides)
        return evaluate(self.agent, self.tasks, self.scorers, **kw)


async def aevaluate(
    agent: Agent,
    tasks: Iterable[Task | dict],
    scorers: Sequence[Any] = (),
    *,
    name: str = "eval",
    trials: int = 1,
    concurrency: int = 8,
    timeout: float | None = None,
    progress: bool = True,
) -> Report:
    task_list = [t if isinstance(t, Task) else Task.from_dict(t, default_id=str(i))
                 for i, t in enumerate(tasks)]
    ids = [t.id for t in task_list]
    if len(set(ids)) != len(ids):
        raise ValueError("task ids must be unique")
    if trials < 1:
        raise ValueError("trials must be >= 1")

    sem = asyncio.Semaphore(concurrency)
    total = len(task_list) * trials
    done = 0

    async def one(task: Task, trial: int) -> TrialResult:
        nonlocal done
        async with sem:
            result = await run_agent(agent, task, timeout=timeout)
        all_scorers = list(scorers) + list(task.scorers)
        scores = list(await asyncio.gather(*(run_scorer(s, task, result) for s in all_scorers)))
        done += 1
        if progress:
            print(f"\r[{name}] {done}/{total}", end="", file=sys.stderr, flush=True)
        return TrialResult(task=task, trial=trial, result=result, scores=scores)

    started = time.time()
    trial_results = await asyncio.gather(
        *(one(t, k) for t in task_list for k in range(trials))
    )
    if progress:
        print(file=sys.stderr)
    return Report(name=name, trials=list(trial_results), n_trials=trials,
                  started_at=started, finished_at=time.time())


def evaluate(agent: Agent, tasks: Iterable[Task | dict], scorers: Sequence[Any] = (),
             **kwargs: Any) -> Report:
    """Synchronous wrapper around :func:`aevaluate`. Don't call from a running event loop."""
    return asyncio.run(aevaluate(agent, tasks, scorers, **kwargs))
