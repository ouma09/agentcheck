"""agentcheck CLI.

    agentcheck run my_evals:suite --trials 3 --out reports/run.json --min-pass-rate 0.9
    agentcheck run my_evals:suite --baseline reports/last.json --html reports/run.html
    agentcheck view reports/run.json --baseline reports/last.json --open

``my_evals:suite`` is a module path and attribute: a ``Suite`` or a zero-arg function
returning one. Exit code is 1 if the pass rate is below ``--min-pass-rate`` (for CI).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import webbrowser
from pathlib import Path
from typing import Any

from .runner import Suite


def _load(target: str) -> Suite:
    if ":" not in target:
        raise SystemExit(f"expected module:attribute, got {target!r}")
    mod_name, attr = target.split(":", 1)
    sys.path.insert(0, os.getcwd())
    obj: Any = getattr(importlib.import_module(mod_name), attr)
    if callable(obj) and not isinstance(obj, Suite):
        obj = obj()
    if not isinstance(obj, Suite):
        raise SystemExit(f"{target} is not a Suite (got {type(obj).__name__})")
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="agentcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run an eval suite")
    r.add_argument("target", help="module:attribute pointing at a Suite")
    r.add_argument("--trials", type=int)
    r.add_argument("--concurrency", type=int)
    r.add_argument("--timeout", type=float)
    r.add_argument("--out", help="write the full JSON report here")
    r.add_argument("--baseline", help="previous JSON report to compare against")
    r.add_argument("--html", help="write an interactive HTML report here")
    r.add_argument("--min-pass-rate", type=float, default=0.0)
    r.add_argument("--quiet", action="store_true")
    v = sub.add_parser("view", help="turn a saved JSON report into an HTML report")
    v.add_argument("report", help="JSON report written by --out or Report.save()")
    v.add_argument("-o", "--output", help="HTML path (default: next to the JSON)")
    v.add_argument("--baseline", help="previous JSON report to compare against")
    v.add_argument("--open", action="store_true", help="open it in the browser")
    a = ap.parse_args(argv)

    if a.cmd == "view":
        return _view(a)

    suite = _load(a.target)
    overrides = {k: v for k, v in
                 {"trials": a.trials, "concurrency": a.concurrency, "timeout": a.timeout}.items()
                 if v is not None}
    report = suite.run(progress=not a.quiet, **overrides)
    report.print()

    if a.out:
        print(f"\nreport written to {report.save(a.out)}")
    if a.html:
        print(f"HTML report written to {report.save_html(a.html, baseline=a.baseline)}")
    if a.baseline:
        with open(a.baseline, encoding="utf-8") as f:
            base = json.load(f)
        before: dict[str, list[bool]] = {}
        for t in base["trials"]:
            before.setdefault(t["task_id"], []).append(t["passed"])
        print(f"\nvs baseline ({base['summary']['pass_rate']:.1%} -> {report.pass_rate:.1%}):")
        for tid, ts in sorted(report.by_task().items()):
            if tid not in before:
                continue
            old = sum(before[tid]) / len(before[tid])
            new = sum(t.passed for t in ts) / len(ts)
            if new != old:
                tag = "REGRESSION" if new < old else "fixed"
                print(f"  {tag:<10} {tid}: {old:.0%} -> {new:.0%}")

    return 0 if report.pass_rate >= a.min_pass_rate else 1


def _view(a: argparse.Namespace) -> int:
    from .html import write_html

    src = Path(a.report)
    data = json.loads(src.read_text(encoding="utf-8"))
    base = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
    out = write_html(data, a.output or src.with_suffix(".html"), base)
    print(f"HTML report written to {out}")
    if a.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
