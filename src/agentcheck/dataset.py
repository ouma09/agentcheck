"""Load tasks from JSON / JSONL files."""

from __future__ import annotations

import json
from pathlib import Path

from .types import Task


def load_tasks(path: str | Path) -> list[Task]:
    """Load tasks from ``.jsonl`` (one object per line) or ``.json`` (a list of objects).

    Each object needs ``input``; ``id``, ``expected``, ``tags`` and ``metadata`` are
    optional. Any other keys are folded into ``metadata`` (e.g. ``secrets``,
    ``canary``, ``tool_sequence``, ``should_refuse``).
    """
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix == ".jsonl":
        rows = []
        for n, line in enumerate(text.splitlines(), 1):
            if line.strip() and not line.lstrip().startswith("//"):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{n}: {e}") from e
    else:
        rows = json.loads(text)
        if not isinstance(rows, list):
            raise ValueError(f"{p}: expected a JSON list of tasks")
    return [Task.from_dict(r, default_id=f"{p.stem}-{i}") for i, r in enumerate(rows)]
