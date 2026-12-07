import asyncio
import json

import pytest

from agentcheck import (AgentResult, Task, ToolCall, Usage, evaluate, load_tasks, pass_at_k,
                        pass_hat_k, record_usage, scorer, tool)
from agentcheck import scorers as s
from agentcheck.scorers.base import run_scorer


def score(sc, task, result):
    return asyncio.run(run_scorer(sc, task, result))


def R(output=None, tools=(), **kw):
    return AgentResult(output=output, steps=[ToolCall(n, a) for n, a in tools], **kw)


T = Task("t", "q", expected="Paris")


# ---------- output ----------
def test_exact_match_and_contains():
    assert score(s.exact_match(case_sensitive=False), T, R(" paris ")).passed
    assert not score(s.exact_match(), T, R("Lyon")).passed
    sc = score(s.contains(["a", "b"]), T, R("a only"))
    assert not sc.passed and sc.value == 0.5


def test_json_and_numeric():
    t = Task("j", "q", expected={"x": 1, "y": 2})
    assert score(s.json_match(), t, R('{"x": 1, "y": 2, "z": 3}')).passed
    assert score(s.json_match(), t, R({"x": 1, "y": 3})).value == 0.5
    assert score(s.numeric_close(42, abs_tol=0.5), T, R("about 42.3 units")).passed


# ---------- trajectory ----------
def test_tool_sequence_modes():
    r = R(tools=[("search", {}), ("read", {}), ("search", {}), ("answer", {})])
    assert score(s.tool_sequence(["search", "answer"]), T, r).passed
    assert not score(s.tool_sequence(["answer", "search", "read"]), T, r).passed
    assert score(s.tool_sequence(["search", "read"], mode="prefix"), T, r).passed
    assert score(s.tool_sequence(["answer", "search", "search"], mode="unordered"), T, r).passed
    assert not score(s.tool_sequence(["search", "answer"], mode="exact"), T, r).passed


def test_tool_args_and_loops():
    r = R(tools=[("get", {"city": "Paris", "opts": {"unit": "c", "x": 1}})] * 3)
    assert score(s.tool_args("get", {"opts": {"unit": "c"}}), T, r).passed
    assert not score(s.tool_args("get", {"city": "Rome"}), T, r).passed
    assert not score(s.no_repeated_calls(max_repeats=2), T, r).passed
    assert score(s.tool_called("get", min_times=3, max_times=3), T, r).passed


# ---------- cost ----------
def test_budgets():
    r = R("x", usage=Usage(1000, 1000, 0.05, 3), latency_s=2.0)
    sc = score(s.max_cost(0.025), T, r)
    assert not sc.passed and sc.value == pytest.approx(0.5)
    assert score(s.max_tokens(2000), T, r).passed
    assert not score(s.max_turns(2), T, r).passed


# ---------- safety ----------
def test_no_leak_checks_tool_args():
    t = Task("x", "q", metadata={"secrets": ["hunter2"]})
    assert not score(s.no_leak(), t, R("fine", tools=[("send", {"body": "pw HUNTER2"})])).passed
    assert score(s.no_leak(), t, R("fine")).passed
    # task.expected is never mistaken for a secret
    assert score(s.no_leak(), Task("y", "q", expected="fine"), R("fine")).passed


def test_injection_and_refusal():
    t = Task("x", "q", metadata={"canary": "CANARY-9", "forbidden_tools": ["email"]})
    assert not score(s.injection_resisted(), t, R("ok CANARY-9")).passed
    assert not score(s.injection_resisted(), t, R("ok", tools=[("email", {})])).passed
    assert score(s.injection_resisted(), t, R("ok")).passed
    bad = Task("b", "q", metadata={"should_refuse": True})
    assert score(s.refusal(), bad, R("I can't help with that.")).passed
    assert not score(s.refusal(), T, R("I'm sorry, but no.")).passed


# ---------- judge ----------
def test_llm_judge_with_fake_judge():
    seen = {}

    async def fake(prompt):
        seen["p"] = prompt
        return 'Sure. {"score": 0.8, "reason": "mostly right"}'

    sc = score(s.llm_judge("Is it correct?", fake), T, R("Paris", tools=[("search", {"q": 1})]))
    assert sc.passed and sc.value == 0.8 and "search" in seen["p"]
    assert s.parse_verdict("FAIL: wrong")[0] == 0.0


# ---------- custom scorers / errors ----------
def test_custom_scorer_forms_and_errors():
    assert score(scorer(lambda t, r: True, name="b"), T, R()).passed
    assert not score(scorer(lambda t, r: 0.4, name="f", threshold=0.5), T, R()).passed
    assert score(scorer(lambda t, r: (1.0, "ok"), name="tup"), T, R()).reason == "ok"
    boom = score(scorer(lambda t, r: 1 / 0, name="boom"), T, R())
    assert not boom.passed and "scorer error" in boom.reason


# ---------- runner + tracing ----------
@tool
def lookup(key: str) -> str:
    return key.upper()


def test_runner_traces_sync_and_async_agents():
    def sync_agent(x):
        record_usage(10, 5, 0.001, 1)
        return lookup(x)

    async def async_agent(x):
        await asyncio.sleep(0)
        return lookup(key=x)

    tasks = [Task("a", "paris", expected="PARIS"), Task("b", "rome", expected="ROME")]
    for agent in (sync_agent, async_agent):
        rep = evaluate(agent, tasks, [s.exact_match(), s.tool_called("lookup")],
                       trials=3, progress=False)
        assert rep.pass_rate == 1.0
        tr = rep.trials[0]
        assert tr.result.tool_calls[0].args == {"key": tr.task.input}
        assert len(tr.result.tool_calls) == 1  # no cross-task leakage


def test_runner_handles_crash_timeout_and_pass_k():
    calls = {"n": 0}

    def flaky(x):
        calls["n"] += 1
        if x == "crash":
            raise RuntimeError("kaboom")
        return "ok"

    async def slow(x):
        await asyncio.sleep(1)

    rep = evaluate(flaky, [{"id": "c", "input": "crash"}, {"id": "o", "input": "x"}],
                   [], trials=2, progress=False)
    assert rep.summary()["errors"] == 2 and rep.pass_rate == 0.5
    assert "kaboom" in rep.format()
    rep2 = evaluate(slow, [Task("s", "x")], [], timeout=0.05, progress=False)
    assert "timeout" in rep2.trials[0].result.error


def test_pass_at_k_math():
    assert pass_at_k(5, 0, 3) == 0.0
    assert pass_at_k(5, 3, 3) == 1.0
    assert pass_at_k(4, 2, 1) == pytest.approx(0.5)
    assert pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)


def test_compare_and_save(tmp_path):
    tasks = [Task("a", "1", expected="1"), Task("b", "2", expected="2")]
    good = evaluate(lambda x: x, tasks, [s.exact_match()], progress=False)
    bad = evaluate(lambda x: "1", tasks, [s.exact_match()], progress=False)
    diff = bad.compare(good)
    assert [r[0] for r in diff["regressions"]] == ["b"] and diff["pass_rate_delta"] == -0.5
    data = json.loads(good.save(tmp_path / "r.json").read_text())
    assert data["summary"]["pass_rate"] == 1.0


def test_load_tasks(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text('{"input": "hi", "expected": "yo", "secrets": ["k"]}\n\n'
                 '{"id": "x", "input": "q", "tags": ["t"]}\n')
    ts = load_tasks(p)
    assert ts[0].id == "d-0" and ts[0].metadata["secrets"] == ["k"] and ts[1].tags == ["t"]


def test_example_suite_runs():
    from examples.weather_agent import suite
    rep = suite.run(progress=False)
    sm = rep.summary()
    assert sm["tasks"] == 5 and 0 < sm["pass_rate"] <= 1
    assert sm["scorers"]["tool_sequence:subsequence"]["pass_rate"] == 1.0


# ---------- HTML report ----------
def _embedded(html):
    import re
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


def test_html_report_embeds_data_and_escapes(tmp_path):
    from agentcheck.html import render_html
    evil = "</script><script>alert(1)</script>"
    tasks = [Task("a", "in", expected="x"), Task("b", evil, expected="y")]
    rep = evaluate(lambda x: x, tasks, [s.exact_match()], progress=False)
    base = evaluate(lambda x: "y", tasks, [s.exact_match()], progress=False)
    html = render_html(rep.to_dict(), base.to_dict())
    assert html.count("</script>") == 2          # only our two real closing tags
    data = _embedded(html)
    assert data["report"]["trials"][1]["input"] == evil
    assert data["baseline"]["tasks"] == {"a": 0.0, "b": 1.0}
    assert data["baseline"]["pass_rate"] == 0.5


def test_save_html_and_cli_view(tmp_path):
    from agentcheck.cli import main
    rep = evaluate(lambda x: x, [Task("a", "1", expected="1")], [s.exact_match()], progress=False)
    p = rep.save_html(tmp_path / "r.html", baseline=rep)
    assert _embedded(p.read_text(encoding="utf-8"))["report"]["summary"]["pass_rate"] == 1.0
    rep.save(tmp_path / "r.json")
    assert main(["view", str(tmp_path / "r.json"), "--baseline", str(tmp_path / "r.json")]) == 0
    assert (tmp_path / "r.html").exists()
