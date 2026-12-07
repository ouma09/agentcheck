"""Render a report as one self-contained HTML file (no network, no build step).

The report JSON is embedded in the page and rendered client-side. Every agent-produced
string is inserted with textContent, never innerHTML, so outputs can't inject markup.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def _baseline_rates(baseline: dict[str, Any] | None) -> dict[str, Any] | None:
    if not baseline:
        return None
    acc: dict[str, list[bool]] = {}
    for t in baseline.get("trials", []):
        acc.setdefault(t["task_id"], []).append(bool(t["passed"]))
    return {
        "pass_rate": baseline.get("summary", {}).get("pass_rate"),
        "tasks": {tid: sum(v) / len(v) for tid, v in acc.items()},
    }


def render_html(report: dict[str, Any], baseline: dict[str, Any] | None = None,
                title: str | None = None) -> str:
    """``report`` and ``baseline`` are ``Report.to_dict()`` outputs (or loaded JSON files)."""
    payload = {
        "report": report,
        "baseline": _baseline_rates(baseline),
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    # Escape "</" so agent output can never close the <script> element early.
    data = json.dumps(payload, default=str).replace("</", "<\\/")
    name = title or report.get("summary", {}).get("name", "eval")
    safe_name = (str(name).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    return _TEMPLATE.replace("__TITLE__", safe_name).replace("__DATA__", data)


def write_html(report: dict[str, Any], path: str | Path,
               baseline: dict[str, Any] | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_html(report, baseline), encoding="utf-8")
    return p


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ · agentcheck</title>
<style>
:root {
  --bg: #f7f7f5; --panel: #ffffff; --text: #1d1d1b; --muted: #6b6b66; --line: #e4e4df;
  --pass: #1f8a4c; --pass-bg: #e3f4ea; --fail: #c4352b; --fail-bg: #fbe7e5;
  --warn: #a86400; --warn-bg: #fdf0d9; --accent: #3557d4; --code: #f2f2ee;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #151514; --panel: #1e1e1c; --text: #ecece8; --muted: #9a9a93; --line: #34342f;
    --pass: #4cc283; --pass-bg: #17321f; --fail: #ef6a5f; --fail-bg: #3a1d1a;
    --warn: #e5a54a; --warn-bg: #3a2c14; --accent: #8aa2ff; --code: #262623;
  }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 28px 24px 64px; }
header { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin-bottom: 20px; }
h1 { font-size: 22px; margin: 0; }
h2 { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted);
  margin: 0 0 10px; font-weight: 600; }
.sub { color: var(--muted); }
.panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px;
  min-width: 0; overflow-x: auto; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 12px; margin-bottom: 16px; }
.card .label { color: var(--muted); font-size: 12px; }
.card .value { font-size: 24px; font-weight: 650; font-variant-numeric: tabular-nums; }
.card .hint { color: var(--muted); font-size: 12px; }
.grid2 { display: grid; grid-template-columns: 3fr 2fr; gap: 16px; margin-bottom: 16px; }
@media (max-width: 800px) { .grid2 { grid-template-columns: 1fr; } }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
th { text-align: left; font-weight: 600; color: var(--muted); font-size: 12px; padding: 6px 8px;
  border-bottom: 1px solid var(--line); white-space: nowrap; }
td { padding: 7px 8px; border-bottom: 1px solid var(--line); vertical-align: middle; }
tr:last-child td { border-bottom: none; }
.num { text-align: right; }
.bar { position: relative; height: 8px; background: var(--code); border-radius: 4px; min-width: 80px; }
.bar > span { position: absolute; inset: 0 auto 0 0; border-radius: 4px; }
.barcell { display: flex; align-items: center; gap: 8px; }
.barcell .bar { flex: 1; }
.barcell b { width: 52px; text-align: right; font-weight: 600; }
.chip { display: inline-flex; align-items: center; gap: 4px; padding: 1px 8px; border-radius: 999px;
  font-size: 12px; font-weight: 600; white-space: nowrap; }
.chip.pass { color: var(--pass); background: var(--pass-bg); }
.chip.fail { color: var(--fail); background: var(--fail-bg); }
.chip.warn { color: var(--warn); background: var(--warn-bg); }
.tag { display: inline-block; padding: 0 6px; margin-right: 4px; border: 1px solid var(--line);
  border-radius: 4px; font-size: 11px; color: var(--muted); }
.controls { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; align-items: center; }
.controls input, .controls select { font: inherit; color: var(--text); background: var(--panel);
  border: 1px solid var(--line); border-radius: 6px; padding: 5px 8px; }
.controls input { flex: 1; min-width: 180px; }
.controls .count { color: var(--muted); margin-left: auto; }
tr.task { cursor: pointer; }
tr.task:hover td { background: var(--code); }
tr.task:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
tr.task td:first-child { width: 18px; color: var(--muted); }
.dots { display: flex; gap: 3px; flex-wrap: wrap; max-width: 220px; }
.dot { width: 10px; height: 10px; border-radius: 2px; }
.dot.p { background: var(--pass); } .dot.f { background: var(--fail); }
.why { color: var(--muted); font-size: 12px; max-width: 340px; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.delta.up { color: var(--pass); } .delta.down { color: var(--fail); font-weight: 600; }
tr.detail > td { background: var(--bg); padding: 14px; }
.trialtabs { display: flex; gap: 4px; flex-wrap: wrap; margin-bottom: 12px; }
.trialtabs button { font: inherit; font-size: 12px; cursor: pointer; border: 1px solid var(--line);
  background: var(--panel); color: var(--text); border-radius: 6px; padding: 3px 10px; }
.trialtabs button.p { border-left: 3px solid var(--pass); }
.trialtabs button.f { border-left: 3px solid var(--fail); }
.trialtabs button[aria-selected="true"] { outline: 2px solid var(--accent); }
.cols { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
@media (max-width: 900px) { .cols { grid-template-columns: 1fr; } }
.box { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px; }
.box h3 { margin: 0 0 8px; font-size: 12px; color: var(--muted); font-weight: 600;
  text-transform: uppercase; letter-spacing: .05em; }
pre { margin: 0; font: 12px/1.5 var(--mono); background: var(--code); padding: 8px 10px;
  border-radius: 6px; white-space: pre-wrap; word-break: break-word; max-height: 320px; overflow: auto; }
.kv { display: grid; grid-template-columns: auto 1fr; gap: 4px 12px; font-size: 13px; margin-bottom: 10px; }
.kv dt { color: var(--muted); } .kv dd { margin: 0; }
.score { display: grid; grid-template-columns: auto 1fr auto; gap: 8px; align-items: baseline;
  padding: 6px 0; border-bottom: 1px dashed var(--line); }
.score:last-child { border-bottom: none; }
.score .reason { grid-column: 2 / 4; color: var(--muted); font-size: 12px; margin-top: -4px; }
.score code { font-family: var(--mono); font-size: 12px; }
.err { color: var(--fail); background: var(--fail-bg); padding: 8px 10px; border-radius: 6px;
  margin-bottom: 10px; font-family: var(--mono); font-size: 12px; white-space: pre-wrap; }
ol.steps { list-style: none; margin: 0; padding: 0; counter-reset: s; }
ol.steps li { position: relative; padding: 0 0 10px 30px; counter-increment: s; }
ol.steps li::before { content: counter(s); position: absolute; left: 0; top: 1px; width: 20px; height: 20px;
  border-radius: 50%; background: var(--code); color: var(--muted); font-size: 11px;
  display: grid; place-items: center; }
ol.steps li.bad::before { background: var(--fail-bg); color: var(--fail); }
.call { font-family: var(--mono); font-size: 12px; word-break: break-word; }
.call .fn { color: var(--accent); font-weight: 600; }
.call .ms { color: var(--muted); }
details summary { cursor: pointer; color: var(--muted); font-size: 12px; margin-top: 2px; }
details pre { margin-top: 4px; }
.empty { color: var(--muted); padding: 20px; text-align: center; }
footer { color: var(--muted); font-size: 12px; margin-top: 24px; }
</style>
</head>
<body>
<main>
  <header>
    <h1 id="title"></h1>
    <span class="sub" id="meta"></span>
  </header>
  <section class="cards" id="cards" aria-label="Summary"></section>
  <section class="grid2">
    <div class="panel"><h2>Scorers</h2><table id="scorers"></table></div>
    <div class="panel"><h2>By tag</h2><table id="tags"></table></div>
  </section>
  <section class="panel">
    <h2>Tasks</h2>
    <div class="controls">
      <input id="q" type="search" placeholder="Search task id, input, output, reason…" aria-label="Search tasks">
      <select id="filter" aria-label="Filter tasks">
        <option value="all">All tasks</option>
        <option value="failing">Any failure</option>
        <option value="flaky">Flaky (some trials fail)</option>
        <option value="broken">Always failing</option>
        <option value="passing">Always passing</option>
        <option value="regressed">Regressed vs baseline</option>
      </select>
      <select id="tag" aria-label="Filter by tag"><option value="">All tags</option></select>
      <select id="sort" aria-label="Sort tasks">
        <option value="worst">Worst first</option>
        <option value="order">Dataset order</option>
        <option value="cost">Cost (high first)</option>
        <option value="latency">Latency (slow first)</option>
      </select>
      <span class="count" id="count"></span>
    </div>
    <table id="tasks"></table>
  </section>
  <footer>Generated by agentcheck · <span id="gen"></span></footer>
</main>

<script type="application/json" id="data">__DATA__</script>
<script>
(() => {
  const { report, baseline, generated } = JSON.parse(document.getElementById("data").textContent);
  const S = report.summary, K = S.trials_per_task;

  // ---------- tiny DOM helper: all text goes through textContent ----------
  function h(tag, attrs, ...kids) {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "class") el.className = v;
      else if (k === "style") el.style.cssText = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else el.setAttribute(k, v === true ? "" : v);
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      el.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return el;
  }
  const pct = (x) => (x * 100).toFixed(x === 1 || x === 0 ? 0 : 1) + "%";
  const usd = (x) => "$" + (x < 0.01 && x > 0 ? x.toFixed(4) : x.toFixed(x < 1 ? 3 : 2));
  const secs = (x) => x == null ? "–" : x < 1 ? Math.round(x * 1000) + " ms" : x.toFixed(2) + " s";
  const color = (x) => x >= 0.999 ? "var(--pass)" : x >= 0.8 ? "var(--warn)" : "var(--fail)";
  const fmt = (v) => typeof v === "string" ? v : JSON.stringify(v, null, 2);
  const bar = (x) => h("div", { class: "barcell" },
    h("div", { class: "bar" }, h("span", { style: `width:${x * 100}%;background:${color(x)}` })),
    h("b", null, pct(x)));
  const statusChip = (rate) => rate >= 0.999 ? h("span", { class: "chip pass" }, "✓ pass")
    : rate <= 0 ? h("span", { class: "chip fail" }, "✗ fail")
    : h("span", { class: "chip warn" }, "~ flaky");

  // ---------- header + cards ----------
  document.getElementById("title").textContent = S.name;
  document.getElementById("meta").textContent =
    `${S.tasks} tasks × ${K} trial${K > 1 ? "s" : ""} · ${secs(S.wall_time_s)} wall time`;
  document.getElementById("gen").textContent = generated;

  const cards = [
    ["Pass rate", pct(S.pass_rate), baseline && baseline.pass_rate != null
      ? deltaText(S.pass_rate - baseline.pass_rate, true) + " vs baseline" : "all trials"],
  ];
  if (K > 1) {
    cards.push([`pass@${K}`, pct(S[`pass@${K}`]), "passes at least once"]);
    cards.push([`pass^${K}`, pct(S[`pass^${K}`]), "passes every time"]);
  }
  cards.push(
    ["Errors", String(S.errors), "agent crashes / timeouts"],
    ["Cost", usd(S.cost_usd.total), usd(S.cost_usd.mean) + " per trial"],
    ["Latency p50", secs(S.latency_s.p50), "p95 " + secs(S.latency_s.p95)],
    ["Tokens / trial", Math.round(S.tokens_mean).toLocaleString(), S.turns_mean.toFixed(1) + " turns"],
    ["Tool calls / trial", S.tool_calls_mean.toFixed(1), ""],
  );
  document.getElementById("cards").append(...cards.map(([l, v, hint]) =>
    h("div", { class: "panel card" }, h("div", { class: "label" }, l),
      h("div", { class: "value" }, v), h("div", { class: "hint" }, hint))));

  function deltaText(d, asPct) {
    if (Math.abs(d) < 1e-9) return "±0";
    return (d > 0 ? "+" : "−") + (asPct ? (Math.abs(d) * 100).toFixed(1) + " pts" : Math.abs(d));
  }

  // ---------- scorers + tags ----------
  const sc = document.getElementById("scorers");
  sc.append(h("tr", null, h("th", null, "Scorer"), h("th", null, "Pass rate"), h("th", { class: "num" }, "Mean")));
  Object.entries(S.scorers).sort((a, b) => a[1].pass_rate - b[1].pass_rate).forEach(([n, v]) =>
    sc.append(h("tr", null, h("td", null, h("code", null, n)), h("td", null, bar(v.pass_rate)),
      h("td", { class: "num" }, v.mean.toFixed(3)))));
  if (!Object.keys(S.scorers).length) sc.append(h("tr", null, h("td", { class: "empty" }, "No scorers")));

  const tg = document.getElementById("tags");
  tg.append(h("tr", null, h("th", null, "Tag"), h("th", null, "Pass rate")));
  Object.entries(S.tags).sort((a, b) => a[1] - b[1]).forEach(([t, r]) =>
    tg.append(h("tr", null, h("td", null, t), h("td", null, bar(r)))));

  // ---------- tasks ----------
  const tasks = [];
  const byId = new Map();
  report.trials.forEach((t) => {
    if (!byId.has(t.task_id)) {
      const task = { id: t.task_id, tags: t.tags || [], input: t.input, expected: t.expected,
        trials: [], order: byId.size };
      byId.set(t.task_id, task); tasks.push(task);
    }
    byId.get(t.task_id).trials.push(t);
  });
  for (const t of tasks) {
    t.trials.sort((a, b) => a.trial - b.trial);
    t.rate = t.trials.filter((x) => x.passed).length / t.trials.length;
    t.cost = avg(t.trials.map((x) => x.result.usage.cost_usd));
    t.latency = avg(t.trials.map((x) => x.result.latency_s || 0));
    t.base = baseline ? baseline.tasks[t.id] : undefined;
    const fails = {};
    t.trials.forEach((x) => {
      if (x.result.error) fails["error"] = (fails["error"] || 0) + 1;
      x.scores.filter((s) => !s.passed).forEach((s) => fails[s.name] = (fails[s.name] || 0) + 1);
    });
    t.why = Object.entries(fails).map(([n, c]) => `${n} ×${c}`).join(", ");
    t.haystack = [t.id, fmt(t.input), ...t.trials.flatMap((x) =>
      [fmt(x.result.output), x.result.error || "", ...x.scores.map((s) => s.reason)])]
      .join("\n").toLowerCase();
  }
  function avg(xs) { return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0; }

  const tagSel = document.getElementById("tag");
  [...new Set(tasks.flatMap((t) => t.tags))].sort().forEach((t) => tagSel.append(h("option", { value: t }, t)));
  if (!baseline) document.querySelector('#filter option[value="regressed"]').remove();

  const open = new Set();
  const selectedTrial = new Map();
  const table = document.getElementById("tasks");
  ["q", "filter", "tag", "sort"].forEach((id) =>
    document.getElementById(id).addEventListener("input", renderTasks));

  function renderTasks() {
    const q = document.getElementById("q").value.trim().toLowerCase();
    const f = document.getElementById("filter").value;
    const tag = tagSel.value;
    const sort = document.getElementById("sort").value;
    let rows = tasks.filter((t) =>
      (!q || t.haystack.includes(q)) && (!tag || t.tags.includes(tag)) &&
      (f === "all" || (f === "failing" && t.rate < 1) || (f === "flaky" && t.rate > 0 && t.rate < 1) ||
       (f === "broken" && t.rate === 0) || (f === "passing" && t.rate === 1) ||
       (f === "regressed" && t.base != null && t.rate < t.base)));
    const key = { worst: (t) => [t.rate, t.order], order: (t) => [t.order],
      cost: (t) => [-t.cost, t.order], latency: (t) => [-t.latency, t.order] }[sort];
    rows.sort((a, b) => { const x = key(a), y = key(b); return x[0] - y[0] || (x[1] ?? 0) - (y[1] ?? 0); });
    document.getElementById("count").textContent = `${rows.length} of ${tasks.length}`;

    table.replaceChildren(h("tr", null, h("th"), h("th", null, "Status"), h("th", null, "Task"),
      h("th", null, "Trials"), h("th", { class: "num" }, "Pass"),
      baseline && h("th", { class: "num" }, "Δ base"),
      h("th", { class: "num" }, "Cost"), h("th", { class: "num" }, "Latency"), h("th", null, "Failing")));
    if (!rows.length) table.append(h("tr", null, h("td", { colspan: 9, class: "empty" }, "No tasks match.")));
    for (const t of rows) {
      const isOpen = open.has(t.id);
      const toggle = () => { isOpen ? open.delete(t.id) : open.add(t.id); renderTasks(); };
      const d = t.base == null ? null : t.rate - t.base;
      table.append(h("tr", { class: "task", tabindex: 0, "aria-expanded": String(isOpen),
          onclick: toggle, onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); } } },
        h("td", null, isOpen ? "▾" : "▸"),
        h("td", null, statusChip(t.rate)),
        h("td", null, h("div", null, h("b", null, t.id)), h("div", null, t.tags.map((x) => h("span", { class: "tag" }, x)))),
        h("td", null, h("div", { class: "dots" }, t.trials.map((x) =>
          h("span", { class: "dot " + (x.passed ? "p" : "f"), title: `trial ${x.trial}: ${x.passed ? "pass" : "fail"}` })))),
        h("td", { class: "num" }, pct(t.rate)),
        baseline && h("td", { class: "num" }, d == null ? h("span", { class: "sub" }, "new")
          : h("span", { class: "delta " + (d > 1e-9 ? "up" : d < -1e-9 ? "down" : "") }, deltaText(d, true))),
        h("td", { class: "num" }, usd(t.cost)),
        h("td", { class: "num" }, secs(t.latency)),
        h("td", null, h("div", { class: "why", title: t.why }, t.why || "—"))));
      if (isOpen) table.append(h("tr", { class: "detail" }, h("td", { colspan: 9 }, renderDetail(t))));
    }
  }

  function renderDetail(t) {
    const firstFail = t.trials.findIndex((x) => !x.passed);
    let idx = selectedTrial.get(t.id) ?? Math.max(firstFail, 0);
    const wrap = h("div");
    const tabs = h("div", { class: "trialtabs", role: "tablist" }, t.trials.map((x, i) =>
      h("button", { role: "tab", class: x.passed ? "p" : "f", "aria-selected": String(i === idx),
        onclick: (e) => { e.stopPropagation(); selectedTrial.set(t.id, i); renderTasks(); } },
        `trial ${x.trial} ${x.passed ? "✓" : "✗"}`)));
    if (t.trials.length > 1) wrap.append(tabs);
    wrap.append(renderTrial(t, t.trials[idx]));
    return wrap;
  }

  function renderTrial(t, x) {
    const r = x.result, u = r.usage;
    const left = h("div", { class: "box" }, h("h3", null, "Run"),
      r.error && h("div", { class: "err" }, r.error),
      h("dl", { class: "kv" },
        h("dt", null, "Latency"), h("dd", null, secs(r.latency_s)),
        h("dt", null, "Tokens"), h("dd", null, `${u.input_tokens.toLocaleString()} in / ${u.output_tokens.toLocaleString()} out`),
        h("dt", null, "Cost"), h("dd", null, usd(u.cost_usd)),
        h("dt", null, "Turns"), h("dd", null, String(u.turns))),
      h("h3", null, "Input"), h("pre", null, fmt(t.input)),
      t.expected != null && [h("h3", { style: "margin-top:10px" }, "Expected"), h("pre", null, fmt(t.expected))],
      h("h3", { style: "margin-top:10px" }, "Output"), h("pre", null, r.output == null ? "(none)" : fmt(r.output)));

    const scores = h("div", { class: "box" }, h("h3", null, "Scores"),
      x.scores.length ? x.scores.map((s) => h("div", { class: "score" },
        h("span", { class: "chip " + (s.passed ? "pass" : "fail") }, s.passed ? "✓" : "✗"),
        h("code", null, s.name), h("span", { class: "sub" }, s.value.toFixed(2)),
        s.reason && h("div", { class: "reason" }, s.reason)))
        : h("div", { class: "sub" }, "No scorers ran."));

    const steps = r.steps || [];
    const traj = h("div", { class: "box", style: "margin-top:14px" },
      h("h3", null, `Trajectory · ${steps.length} step${steps.length === 1 ? "" : "s"}`),
      steps.length ? h("ol", { class: "steps" }, steps.map((s) => s.type === "tool_call"
        ? h("li", { class: s.error ? "bad" : "" },
            h("div", { class: "call" }, h("span", { class: "fn" }, s.name),
              "(", Object.entries(s.args || {}).map(([k, v], i) => [i ? ", " : "", k, "=", JSON.stringify(v)]), ")",
              s.duration_s != null && h("span", { class: "ms" }, "  " + secs(s.duration_s))),
            s.error ? h("div", { class: "err", style: "margin:4px 0 0" }, s.error)
              : h("details", null, h("summary", null, "result"), h("pre", null, fmt(s.result))))
        : h("li", null, h("div", { class: "sub" }, s.role), h("pre", null, s.content))))
        : h("div", { class: "sub" }, "No steps recorded."));

    return h("div", null, h("div", { class: "cols" }, left, h("div", null, scores, traj)));
  }

  renderTasks();
})();
</script>
</body>
</html>
"""
