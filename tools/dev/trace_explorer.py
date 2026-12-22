"""Generate a developer-only HTML report for BehaveAgent local traces.

Usage:
    python -m tools.dev.trace_explorer <experiment-root-or-trace-dir>
"""

from __future__ import annotations

import argparse
import json
import re
import webbrowser
from html import escape
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _index_from_name(path: Path) -> int:
    match = re.search(r"_(\d+)\.json$", path.name)
    return int(match.group(1)) if match else 0


def resolve_trace_dir(path: str | Path) -> Path:
    """Resolve an experiment root, traces folder, trace summary, or run folder."""
    candidate = Path(path).expanduser().resolve()
    if candidate.is_file() and candidate.name == "trace_summary.json":
        return candidate.parent
    if candidate.is_dir() and (candidate / "trace_summary.json").exists():
        return candidate

    traces_dir = candidate / "logs" / "traces"
    if not traces_dir.exists() and candidate.name == "traces":
        traces_dir = candidate
    summaries = sorted(traces_dir.glob("*/trace_summary.json"), key=lambda item: item.stat().st_mtime)
    if summaries:
        return summaries[-1].parent

    raise FileNotFoundError(
        f"No trace run found for {candidate}. Expected a trace run folder or experiment_root/logs/traces/*."
    )


def load_trace_run(path: str | Path) -> dict[str, Any]:
    """Load one saved local trace run from disk."""
    trace_dir = resolve_trace_dir(path)
    summary_path = trace_dir / "trace_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing trace summary: {summary_path}")

    llm_paths = sorted(trace_dir.glob("llm_call_*.json"), key=_index_from_name)
    tool_paths = sorted(trace_dir.glob("tool_batch_*.json"), key=_index_from_name)
    summary = _read_json(summary_path)
    return {
        "trace_dir": str(trace_dir),
        "run_id": summary.get("run_id") or trace_dir.name,
        "summary_path": str(summary_path),
        "summary": summary,
        "llm_calls": [{"path": str(path), "payload": _read_json(path)} for path in llm_paths],
        "tool_batches": [{"path": str(path), "payload": _read_json(path)} for path in tool_paths],
    }


def _tool_call_names(payload: dict[str, Any]) -> list[str]:
    response = payload.get("response") if isinstance(payload.get("response"), dict) else {}
    calls = response.get("tool_calls") if isinstance(response, dict) else []
    names = []
    for call in calls or []:
        if isinstance(call, dict) and call.get("name"):
            names.append(str(call["name"]))
    return names


def _format_seconds(value: Any) -> str:
    try:
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        return "n/a"


def _format_tokens(usage: dict[str, Any] | None) -> str:
    if not isinstance(usage, dict):
        return "0 tokens"
    total = usage.get("total_tokens") or 0
    return f"{total:,} tokens"


def _node(
    *,
    node_id: str,
    kind: str,
    title: str,
    subtitle: str,
    payload: dict[str, Any],
    path: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": node_id,
        "kind": kind,
        "title": title,
        "subtitle": subtitle,
        "metrics": metrics or {},
        "path": path,
        "payload": payload,
    }


def _append_edge(edges: list[dict[str, str]], source: str, target: str, label: str) -> None:
    edges.append({"source": source, "target": target, "label": label})


def build_trace_graph(run: dict[str, Any]) -> dict[str, Any]:
    """Convert saved trace files into graph nodes and edges for the HTML view."""
    summary = run.get("summary") if isinstance(run.get("summary"), dict) else {}
    metrics = summary.get("run_metrics") if isinstance(summary.get("run_metrics"), dict) else {}
    nodes: list[dict[str, Any]] = [
        _node(
            node_id="run",
            kind="run",
            title=f"Run {run.get('run_id') or summary.get('run_id') or 'unknown'}",
            subtitle=f"{summary.get('status', 'unknown')} · {summary.get('model', 'model n/a')}",
            payload=summary,
            path=run.get("summary_path"),
            metrics={
                "wall_time_s": metrics.get("wall_time_s"),
                "llm_calls": (metrics.get("llm") or {}).get("calls"),
                "total_tokens": (metrics.get("llm") or {}).get("total_tokens"),
                "tool_batches": (metrics.get("tools") or {}).get("batches"),
            },
        )
    ]
    edges: list[dict[str, str]] = []
    last_node_id = "run"

    events: list[dict[str, Any]] = []
    for item in run.get("llm_calls") or []:
        payload = item.get("payload") or {}
        events.append(
            {
                "event_type": "llm_call",
                "index": int(payload.get("index") or _index_from_name(Path(item.get("path", "")))),
                "recorded_at": payload.get("recorded_at") or "",
                "path": item.get("path"),
                "payload": payload,
            }
        )
    for item in run.get("tool_batches") or []:
        payload = item.get("payload") or {}
        events.append(
            {
                "event_type": "tool_batch",
                "index": int(payload.get("index") or _index_from_name(Path(item.get("path", "")))),
                "recorded_at": payload.get("recorded_at") or "",
                "path": item.get("path"),
                "payload": payload,
            }
        )
    events.sort(key=lambda event: (event["recorded_at"], event["event_type"] != "llm_call", event["index"]))

    for event in events:
        payload = event["payload"]
        index = event["index"]
        if event["event_type"] == "llm_call":
            node_id = f"llm_{index}"
            nodes.append(
                _node(
                    node_id=node_id,
                    kind="llm_call",
                    title=f"LLM call {index}",
                    subtitle=f"{payload.get('model', 'model n/a')} · {_format_tokens(payload.get('usage'))} · {_format_seconds(payload.get('latency_s'))}",
                    payload=payload,
                    path=event.get("path"),
                    metrics={
                        "latency_s": payload.get("latency_s"),
                        "input_tokens": (payload.get("usage") or {}).get("input_tokens"),
                        "output_tokens": (payload.get("usage") or {}).get("output_tokens"),
                        "total_tokens": (payload.get("usage") or {}).get("total_tokens"),
                        "sent_messages": len(payload.get("sent_messages") or []),
                    },
                )
            )
            _append_edge(edges, last_node_id, node_id, "starts" if last_node_id == "run" else "next")
            last_node_id = node_id

            tool_names = _tool_call_names(payload)
            if tool_names:
                decision_id = f"decision_{index}"
                nodes.append(
                    _node(
                        node_id=decision_id,
                        kind="decision",
                        title="Decision: call tools",
                        subtitle=", ".join(tool_names),
                        payload={"tool_calls": (payload.get("response") or {}).get("tool_calls") or []},
                        metrics={"tool_call_count": len(tool_names)},
                    )
                )
                _append_edge(edges, node_id, decision_id, "requests")
                last_node_id = decision_id
            continue

        tool_names = [str(name) for name in payload.get("tool_names") or []]
        node_id = f"tool_{index}"
        nodes.append(
            _node(
                node_id=node_id,
                kind="tool_batch",
                title=f"Tool batch {index}",
                subtitle=", ".join(tool_names) or "tools n/a",
                payload=payload,
                path=event.get("path"),
                metrics={
                    "latency_s": payload.get("latency_s"),
                    "tool_names": tool_names,
                    "result_messages": len(payload.get("result_messages") or []),
                },
            )
        )
        _append_edge(
            edges, last_node_id, node_id, "executes" if last_node_id.startswith("decision_") else "next"
        )
        last_node_id = node_id

    return {
        "run_id": run.get("run_id"),
        "trace_dir": run.get("trace_dir"),
        "summary": summary,
        "nodes": nodes,
        "edges": edges,
    }


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title}</title>
  <style>
    :root {{
      --bg: #f7f8fb;
      --panel: #ffffff;
      --ink: #172033;
      --muted: #607086;
      --line: #c9d2df;
      --run: #435a78;
      --llm: #2f7d6d;
      --decision: #9a6b1f;
      --tool: #6f4aa5;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--ink);
    }}
    header {{
      padding: 18px 22px 14px;
      background: #182235;
      color: white;
      border-bottom: 1px solid #101827;
    }}
    header h1 {{ margin: 0; font-size: 20px; letter-spacing: 0; }}
    header p {{ margin: 6px 0 0; color: #c7d2e3; font-size: 13px; }}
    main {{
      display: grid;
      grid-template-columns: minmax(720px, 1fr) minmax(420px, 34vw);
      gap: 14px;
      padding: 14px;
      min-height: calc(100vh - 74px);
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid #dce3ec;
      border-radius: 8px;
      overflow: hidden;
      box-shadow: 0 10px 24px rgba(23, 32, 51, 0.05);
    }}
    .panel-title {{
      padding: 12px 14px;
      font-weight: 700;
      border-bottom: 1px solid #e4eaf2;
      background: #fbfcfe;
    }}
    #graphWrap {{
      overflow: auto;
      height: calc(100vh - 128px);
      padding: 8px;
    }}
    svg {{ display: block; min-width: 100%; }}
    .edge {{ stroke: var(--line); stroke-width: 2; fill: none; marker-end: url(#arrow); }}
    .edge-label {{ fill: var(--muted); font-size: 11px; }}
    .node rect {{
      rx: 7;
      stroke-width: 1.4;
      filter: drop-shadow(0 4px 8px rgba(22, 32, 50, 0.08));
      cursor: pointer;
    }}
    .node text {{ pointer-events: none; }}
    .node-title {{ fill: white; font-size: 13px; font-weight: 700; }}
    .node-subtitle {{ fill: rgba(255,255,255,0.88); font-size: 11px; }}
    .node.run rect {{ fill: var(--run); stroke: #2f4057; }}
    .node.llm_call rect {{ fill: var(--llm); stroke: #236256; }}
    .node.decision rect {{ fill: var(--decision); stroke: #765017; }}
    .node.tool_batch rect {{ fill: var(--tool); stroke: #56377f; }}
    .node.selected rect {{ stroke: #121826; stroke-width: 3; }}
    #details {{
      height: calc(100vh - 128px);
      overflow: auto;
      padding: 14px;
    }}
    .kv {{
      display: grid;
      grid-template-columns: 130px 1fr;
      gap: 8px 12px;
      font-size: 13px;
      margin: 10px 0 14px;
    }}
    .key {{ color: var(--muted); }}
    .badge {{
      display: inline-block;
      border-radius: 999px;
      background: #eef3f8;
      padding: 3px 8px;
      margin: 0 5px 5px 0;
      font-size: 12px;
      color: #29374a;
    }}
    pre {{
      white-space: pre-wrap;
      word-break: break-word;
      background: #111827;
      color: #dbeafe;
      padding: 12px;
      border-radius: 7px;
      font-size: 12px;
      line-height: 1.45;
      overflow: auto;
    }}
    button {{
      border: 1px solid #cfd8e6;
      background: white;
      color: var(--ink);
      border-radius: 6px;
      padding: 7px 10px;
      margin: 0 6px 8px 0;
      cursor: pointer;
    }}
    button:hover {{ background: #f0f4f9; }}
  </style>
</head>
<body>
  <header>
    <h1>BehaveAgent Trace Explorer</h1>
    <p id="subtitle"></p>
  </header>
  <main>
    <section class="panel">
      <div class="panel-title">Run Graph</div>
      <div id="graphWrap"><svg id="graph"></svg></div>
    </section>
    <aside class="panel">
      <div class="panel-title">Node Inspector</div>
      <div id="details"></div>
    </aside>
  </main>
  <script>
    window.TRACE_GRAPH = {graph_json};
    const graph = window.TRACE_GRAPH;
    const svg = document.getElementById('graph');
    const details = document.getElementById('details');
    document.getElementById('subtitle').textContent = `${{graph.run_id || 'unknown run'}} · ${{graph.trace_dir || ''}}`;

    const colors = {{
      run: '#435a78',
      llm_call: '#2f7d6d',
      decision: '#9a6b1f',
      tool_batch: '#6f4aa5'
    }};
    const xByKind = {{ run: 40, llm_call: 300, decision: 560, tool_batch: 820 }};
    const width = 220;
    const height = 76;
    const yGap = 112;
    const positions = new Map();

    function textLine(parent, text, x, y, className) {{
      const node = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      node.setAttribute('x', x);
      node.setAttribute('y', y);
      node.setAttribute('class', className);
      node.textContent = text.length > 34 ? text.slice(0, 31) + '...' : text;
      parent.appendChild(node);
    }}

    function render() {{
      const totalHeight = Math.max(420, graph.nodes.length * yGap + 80);
      svg.setAttribute('width', 1100);
      svg.setAttribute('height', totalHeight);
      svg.innerHTML = `
        <defs>
          <marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth">
            <path d="M0,0 L0,6 L9,3 z" fill="#c9d2df"></path>
          </marker>
        </defs>
      `;

      graph.nodes.forEach((node, index) => {{
        const x = xByKind[node.kind] || 300;
        const y = 30 + index * yGap;
        positions.set(node.id, {{ x, y, cx: x + width / 2, cy: y + height / 2 }});
      }});

      graph.edges.forEach(edge => {{
        const source = positions.get(edge.source);
        const target = positions.get(edge.target);
        if (!source || !target) return;
        const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
        const midY = (source.cy + target.cy) / 2;
        path.setAttribute('d', `M${{source.cx}},${{source.cy}} C${{source.cx}},${{midY}} ${{target.cx}},${{midY}} ${{target.cx}},${{target.cy - height / 2}}`);
        path.setAttribute('class', 'edge');
        svg.appendChild(path);
        const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
        label.setAttribute('x', (source.cx + target.cx) / 2 - 18);
        label.setAttribute('y', midY - 5);
        label.setAttribute('class', 'edge-label');
        label.textContent = edge.label || '';
        svg.appendChild(label);
      }});

      graph.nodes.forEach(node => {{
        const pos = positions.get(node.id);
        const group = document.createElementNS('http://www.w3.org/2000/svg', 'g');
        group.setAttribute('class', `node ${{node.kind}}`);
        group.dataset.nodeId = node.id;
        const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
        rect.setAttribute('x', pos.x);
        rect.setAttribute('y', pos.y);
        rect.setAttribute('width', width);
        rect.setAttribute('height', height);
        group.appendChild(rect);
        textLine(group, node.title || node.id, pos.x + 14, pos.y + 27, 'node-title');
        textLine(group, node.subtitle || '', pos.x + 14, pos.y + 50, 'node-subtitle');
        group.addEventListener('click', () => selectNode(node.id));
        svg.appendChild(group);
      }});
      selectNode(graph.nodes[0]?.id);
    }}

    function renderValue(value) {{
      if (Array.isArray(value)) return value.map(v => `<span class="badge">${{String(v)}}</span>`).join('');
      if (value && typeof value === 'object') return `<pre>${{JSON.stringify(value, null, 2)}}</pre>`;
      return String(value ?? '');
    }}

    function selectNode(nodeId) {{
      const node = graph.nodes.find(item => item.id === nodeId);
      if (!node) return;
      document.querySelectorAll('.node').forEach(el => el.classList.toggle('selected', el.dataset.nodeId === nodeId));
      const metrics = node.metrics || {{}};
      const metricRows = Object.entries(metrics)
        .map(([key, value]) => `<div class="key">${{key}}</div><div>${{renderValue(value)}}</div>`)
        .join('');
      details.innerHTML = `
        <h2>${{node.title || node.id}}</h2>
        <p>${{node.subtitle || ''}}</p>
        <div class="kv">
          <div class="key">kind</div><div>${{node.kind}}</div>
          <div class="key">file</div><div>${{node.path || 'generated'}}</div>
          ${{metricRows}}
        </div>
        <button onclick="copyNodeJson('${{node.id}}')">Copy node JSON</button>
        <button onclick="copyPayloadJson('${{node.id}}')">Copy payload JSON</button>
        <h3>Payload</h3>
        <pre>${{JSON.stringify(node.payload || {{}}, null, 2)}}</pre>
      `;
    }}

    window.copyNodeJson = function(nodeId) {{
      const node = graph.nodes.find(item => item.id === nodeId);
      navigator.clipboard.writeText(JSON.stringify(node, null, 2));
    }};
    window.copyPayloadJson = function(nodeId) {{
      const node = graph.nodes.find(item => item.id === nodeId);
      navigator.clipboard.writeText(JSON.stringify(node?.payload || {{}}, null, 2));
    }};
    render();
  </script>
</body>
</html>
"""


def write_html_report(graph: dict[str, Any], output_path: str | Path) -> str:
    """Write a standalone HTML trace report and return its path."""
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    title = f"BehaveAgent Trace Explorer - {graph.get('run_id') or 'run'}"
    graph_json = json.dumps(graph, ensure_ascii=False).replace("</", "<\\/")
    html = HTML_TEMPLATE.format(title=escape(title), graph_json=graph_json)
    output.write_text(html, encoding="utf-8")
    return str(output)


def default_output_path(trace_dir: str | Path) -> Path:
    return Path(trace_dir).expanduser().resolve() / "trace_explorer.html"


def generate_report(path: str | Path, output: str | Path | None = None) -> str:
    run = load_trace_run(path)
    graph = build_trace_graph(run)
    return write_html_report(graph, output or default_output_path(run["trace_dir"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a developer-only HTML report for BehaveAgent traces."
    )
    parser.add_argument(
        "path", help="Experiment root, logs/traces folder, trace run folder, or trace_summary.json"
    )
    parser.add_argument(
        "-o", "--output", help="Output HTML path. Defaults to <trace-run>/trace_explorer.html"
    )
    parser.add_argument(
        "--open", action="store_true", help="Open the generated report in the default browser"
    )
    args = parser.parse_args(argv)

    output = generate_report(args.path, args.output)
    print(output)
    if args.open:
        webbrowser.open(Path(output).resolve().as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
