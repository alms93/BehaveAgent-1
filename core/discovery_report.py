"""Render a discovery run's final report as self-contained HTML and PDF.

The synthesis role writes ``final_report.md``; this module assembles it with a
run overview, the hypothesis evidence ledger, and the figure artifacts the run
produced into ``final_report.html``, then prints that to ``final_report.pdf``
with QtWebEngine in an offscreen subprocess. PyQt6 is only imported in the
subprocess so importing this module stays headless-safe.
"""

from __future__ import annotations

import base64
import html as html_module
import json
import logging
import math
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

from core.file_store import atomic_write_json

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_PDF_RENDER_TIMEOUT_S = 180
_HYPOTHESIS_EVIDENCE_DIR = "hypothesis_evidence_figures"
_HYPOTHESIS_EVIDENCE_MANIFEST = "manifest.json"
_HYPOTHESIS_EVIDENCE_MAX_PANELS = 6

_PAGE_CSS = """
  body {
    font-family: "DejaVu Sans", "Helvetica Neue", Arial, sans-serif;
    font-size: 10.5pt; line-height: 1.45; color: #1a1a1a; margin: 0;
  }
  h1 { font-size: 20pt; margin: 0 0 2pt 0; }
  h2 { font-size: 14pt; margin: 18pt 0 6pt 0; border-bottom: 1.5pt solid #2c5f8a; padding-bottom: 2pt; color: #2c5f8a; }
  h3 { font-size: 11.5pt; margin: 12pt 0 4pt 0; color: #333; }
  p { margin: 5pt 0; }
  table { border-collapse: collapse; width: 100%; margin: 7pt 0; font-size: 9pt; }
  th, td { border: 0.6pt solid #999; padding: 3pt 5pt; text-align: left; vertical-align: top; }
  th { background: #eef3f8; }
  code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.5pt; background: #f2f2f2; padding: 0 2pt; }
  .cover { border-bottom: 2.5pt solid #2c5f8a; padding-bottom: 8pt; margin-bottom: 10pt; }
  .cover .subtitle { color: #555; font-size: 11pt; margin-top: 2pt; }
  .overview-grid { width: 100%; margin: 8pt 0; }
  .overview-grid td { border: none; padding: 1.5pt 10pt 1.5pt 0; font-size: 9.5pt; }
  .overview-grid td.k { color: #555; white-space: nowrap; width: 1%; }
  .figure { page-break-inside: avoid; margin: 12pt 0; text-align: center; }
  .figure img { max-width: 100%; max-height: 168mm; border: 0.6pt solid #ccc; }
  .figure .caption { font-size: 8.5pt; color: #444; margin-top: 3pt; text-align: left; }
  .figure .caption b { color: #222; }
  .verdict { font-weight: bold; }
  .verdict-supported { color: #1e7d32; }
  .verdict-partially-supported { color: #4b7f2a; }
  .verdict-not-supported { color: #875f00; }
  .verdict-contradicted { color: #b03030; }
  .verdict-confounded { color: #b06a00; }
  .verdict-inconclusive { color: #666; }
  .verdict-untested { color: #777; }
  .theme-block { page-break-inside: avoid; margin-top: 10pt; }
  .theme-meta { color: #555; font-size: 8.5pt; margin: -2pt 0 4pt 0; }
  .section-break { page-break-before: always; }
  .footer-note { color: #777; font-size: 8pt; margin-top: 14pt; }
"""


def _read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _escape(value: Any) -> str:
    return html_module.escape(str(value if value is not None else ""))


def _normalize_artifact_reference(value: str) -> str:
    text = str(value or "").strip().lower()
    for suffix in ("_artifacts", "_artifact"):
        if text.endswith(suffix):
            text = text[: -len(suffix)]
    return text


def _run_referenced_labels(state: dict, report_markdown: str) -> set[str]:
    references: set[str] = set()
    for round_entry in state.get("rounds") or []:
        for analysis in round_entry.get("analyses") or []:
            result = analysis.get("result") or {}
            for key in ("artifact_ids", "published_result_ids"):
                for artifact_id in result.get(key) or []:
                    normalized = _normalize_artifact_reference(artifact_id)
                    if normalized:
                        references.add(normalized)
    for match in re.findall(r"[A-Za-z0-9_/.-]{4,}", report_markdown):
        normalized = _normalize_artifact_reference(match)
        if normalized:
            references.add(normalized)
    return references


def _label_is_referenced(label: str, references: set[str]) -> bool:
    normalized = _normalize_artifact_reference(label)
    if not normalized:
        return False
    if normalized in references:
        return True
    return any(
        reference.startswith(normalized) or normalized.startswith(reference) for reference in references
    )


def _load_image_artifacts(experiment_root: Path) -> list[dict]:
    registry_path = experiment_root / "long_term_memory" / "artifacts.json"
    if not registry_path.exists():
        return []
    try:
        registry = _read_json(registry_path)
    except Exception:
        logger.warning("Could not read artifact registry for discovery report.", exc_info=True)
        return []
    artifacts = registry.get("artifacts") if isinstance(registry, dict) else registry
    if not isinstance(artifacts, list):
        return []
    figures = []
    seen_paths: set[str] = set()
    for entry in artifacts:
        if not isinstance(entry, dict):
            continue
        path = str(entry.get("path") or "")
        if Path(path).suffix.lower() not in _IMAGE_SUFFIXES:
            continue
        if path in seen_paths or not os.path.exists(path):
            continue
        seen_paths.add(path)
        figures.append(
            {
                "label": str(entry.get("label") or ""),
                "key": str(entry.get("key") or ""),
                "path": path,
                "qa_status": str(entry.get("qa_status") or "") or None,
                "source_video": str(entry.get("source_video") or "") or None,
            }
        )
    figures.sort(key=lambda item: (item["label"], item["key"]))
    return figures


def _select_figures(experiment_root: Path, state: dict, report_markdown: str) -> list[dict]:
    references = _run_referenced_labels(state, report_markdown)
    return [
        figure
        for figure in _load_image_artifacts(experiment_root)
        if _label_is_referenced(figure["label"], references)
    ]


def _completed_evidence_tasks(state: dict) -> list[dict]:
    """Return completed task evidence, preferring the canonical task ledger."""

    tasks: list[dict] = []
    seen: set[str] = set()
    for task in state.get("analysis_tasks") or []:
        if not isinstance(task, dict):
            continue
        result = task.get("result") if isinstance(task.get("result"), dict) else {}
        status = str(task.get("status") or result.get("status") or "").strip().lower()
        if status != "complete":
            continue
        task_id = str(task.get("id") or "").strip()
        if not task_id:
            continue
        seen.add(task_id.lower())
        tasks.append(
            {
                "id": task_id,
                "hypothesis_ids": task.get("hypothesis_ids") or [],
                "question": str(task.get("question") or ""),
                "task_type": str(task.get("task_type") or ""),
                "decision_role": str(task.get("decision_role") or ""),
                "artifact_ids": result.get("artifact_ids") or [],
                "published_result_ids": result.get("published_result_ids") or [],
            }
        )

    # Older runs may predate the canonical analysis_tasks ledger. Preserve
    # reportability from their round-level evidence without creating a second
    # scientific source of truth.
    for round_entry in state.get("rounds") or []:
        if not isinstance(round_entry, dict):
            continue
        for analysis in round_entry.get("analyses") or []:
            if not isinstance(analysis, dict):
                continue
            result = analysis.get("result") if isinstance(analysis.get("result"), dict) else {}
            status = str(result.get("status") or "complete").strip().lower()
            if status != "complete":
                continue
            task_id = str(analysis.get("task_id") or "").strip()
            if not task_id or task_id.lower() in seen:
                continue
            seen.add(task_id.lower())
            hypothesis_ids = analysis.get("hypothesis_ids") or []
            if not hypothesis_ids and analysis.get("hypothesis_id"):
                hypothesis_ids = [analysis["hypothesis_id"]]
            tasks.append(
                {
                    "id": task_id,
                    "hypothesis_ids": hypothesis_ids,
                    "question": "",
                    "task_type": "",
                    "decision_role": "",
                    "artifact_ids": result.get("artifact_ids") or [],
                    "published_result_ids": result.get("published_result_ids") or [],
                }
            )
    return tasks


def _task_presentation_rank(task: dict) -> tuple[int, int, str]:
    decision_rank = {"decisive": 0, "supporting": 1, "prerequisite": 2}
    type_rank = {
        "discriminating": 0,
        "inferential": 1,
        "integration": 2,
        "descriptive": 3,
        "qa": 4,
        "data_preparation": 5,
    }
    return (
        decision_rank.get(str(task.get("decision_role") or "").lower(), 3),
        type_rank.get(str(task.get("task_type") or "").lower(), 6),
        str(task.get("id") or ""),
    )


def _hypothesis_figure_sources(
    hypothesis: dict,
    tasks: list[dict],
    image_artifacts: list[dict],
) -> list[dict]:
    hypothesis_id = str(hypothesis.get("id") or "").strip().lower()
    linked_tasks = sorted(
        (
            task
            for task in tasks
            if hypothesis_id in {str(value).strip().lower() for value in task.get("hypothesis_ids") or []}
        ),
        key=_task_presentation_rank,
    )
    selected: list[dict] = []
    seen_paths: set[str] = set()
    for task in linked_tasks:
        references = {
            _normalize_artifact_reference(value)
            for value in [
                *(task.get("artifact_ids") or []),
                *(task.get("published_result_ids") or []),
            ]
            if _normalize_artifact_reference(value)
        }
        for figure in image_artifacts:
            if figure["path"] in seen_paths or not _label_is_referenced(figure["label"], references):
                continue
            seen_paths.add(figure["path"])
            selected.append({**figure, "task": task})
            if len(selected) >= _HYPOTHESIS_EVIDENCE_MAX_PANELS:
                return selected
    return selected


def _safe_file_stem(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip()).strip("._")
    return cleaned[:120] or "hypothesis"


def _render_hypothesis_evidence_plate(
    hypothesis: dict,
    sources: list[dict],
    output_path: Path,
) -> None:
    """Compose registered evidence figures without recomputing scientific data."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    panel_count = len(sources)
    columns = 1 if panel_count == 1 else 2
    rows = max(1, math.ceil(panel_count / columns))
    figure, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 2.0 + 4.8 * rows),
        squeeze=False,
    )
    title_lines = textwrap.wrap(
        f"{hypothesis.get('id', 'Hypothesis')} — {hypothesis.get('claim') or ''}",
        width=118,
    ) or [str(hypothesis.get("id") or "Hypothesis")]
    figure.text(
        0.012,
        0.985,
        "\n".join(title_lines),
        fontsize=14,
        fontweight="bold",
        ha="left",
        va="top",
    )
    verdict = str(hypothesis.get("verdict") or "untested").upper()
    confidence = str(hypothesis.get("confidence") or "not stated")
    subtitle_y = 0.955 - (0.038 * len(title_lines))
    figure.text(
        0.012,
        subtitle_y,
        f"Adjudicated verdict: {verdict}  |  Confidence: {confidence}  |  "
        "Panels reuse registered evidence; no analysis was recomputed.",
        fontsize=9,
        color="#333333",
    )
    for index, axis in enumerate(axes.flat):
        if index >= panel_count:
            axis.axis("off")
            continue
        source = sources[index]
        try:
            axis.imshow(mpimg.imread(source["path"]))
        except Exception:
            logger.warning("Could not render hypothesis evidence panel %s", source["path"], exc_info=True)
            axis.text(0.5, 0.5, "Source figure could not be rendered", ha="center", va="center")
        axis.axis("off")
        task = source.get("task") or {}
        question = str(task.get("question") or source.get("key") or source.get("label") or "")
        caption = textwrap.shorten(" ".join(question.split()), width=95, placeholder="…")
        axis.set_title(
            f"{chr(65 + index)}  {caption}\nSource: {task.get('id') or source.get('label')}",
            loc="left",
            fontsize=9,
            pad=7,
        )
    figure.subplots_adjust(
        top=max(0.62, subtitle_y - 0.055),
        bottom=0.025,
        left=0.02,
        right=0.98,
        hspace=0.24,
        wspace=0.06,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, facecolor="white")
    plt.close(figure)


def _build_hypothesis_evidence_plates(
    run_path: Path,
    experiment_root: Path,
    state: dict,
) -> list[dict]:
    """Build reader-facing plates for settled high-value hypotheses."""

    tasks = _completed_evidence_tasks(state)
    image_artifacts = _load_image_artifacts(experiment_root)
    output_dir = run_path / _HYPOTHESIS_EVIDENCE_DIR
    records: list[dict] = []
    for hypothesis in state.get("hypotheses") or []:
        if not isinstance(hypothesis, dict):
            continue
        verdict = str(hypothesis.get("verdict") or "untested").strip().lower()
        priority = str(hypothesis.get("priority") or "high").strip().lower()
        if verdict not in {
            "supported",
            "partially_supported",
            "not_supported",
            "contradicted",
            "inconclusive",
            "confounded",
        } or priority not in {"high", "medium"}:
            continue
        sources = _hypothesis_figure_sources(hypothesis, tasks, image_artifacts)
        if not sources:
            continue
        hypothesis_id = str(hypothesis.get("id") or "hypothesis")
        output_path = output_dir / f"{_safe_file_stem(hypothesis_id)}_evidence_synthesis.png"
        _render_hypothesis_evidence_plate(hypothesis, sources, output_path)
        records.append(
            {
                "hypothesis_id": hypothesis_id,
                "claim": str(hypothesis.get("claim") or ""),
                "verdict": verdict,
                "confidence": str(hypothesis.get("confidence") or ""),
                "path": str(output_path),
                "source_artifact_labels": [source["label"] for source in sources],
                "source_task_ids": list(
                    dict.fromkeys(str((source.get("task") or {}).get("id") or "") for source in sources)
                ),
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / _HYPOTHESIS_EVIDENCE_MANIFEST, {"figures": records})
    return records


def _embed_image(path: str) -> str | None:
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    suffix = Path(path).suffix.lower().lstrip(".")
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    return f"data:image/{mime};base64,{base64.b64encode(data).decode('ascii')}"


def _markdown_to_html(text: str) -> str:
    import markdown

    # The cover block already carries the report title; drop a leading H1 so
    # the synthesis markdown does not repeat it.
    text = re.sub(r"\A\s*#\s+[^\n]*\n+", "", str(text or ""))
    return markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])


def _verdict_class(verdict: str) -> str:
    verdict = str(verdict or "untested").strip().lower()
    allowed = {
        "supported",
        "partially_supported",
        "not_supported",
        "contradicted",
        "confounded",
        "inconclusive",
        "untested",
    }
    normalized = verdict if verdict in allowed else "untested"
    return f"verdict verdict-{normalized.replace('_', '-')}"


def _hypotheses_table(hypotheses: list[dict], themes: list[dict] | None = None) -> str:
    if not hypotheses:
        return "<p>No hypotheses were recorded for this run.</p>"
    theme_records = [item for item in themes or [] if isinstance(item, dict)]
    theme_by_id = {
        str(item.get("id") or "").strip(): item for item in theme_records if str(item.get("id") or "").strip()
    }
    ordered_theme_ids = list(theme_by_id)
    grouped: dict[str, list[dict]] = {theme_id: [] for theme_id in ordered_theme_ids}
    ungrouped: list[dict] = []
    for item in hypotheses:
        if not isinstance(item, dict):
            continue
        theme_id = str(item.get("theme_id") or "").strip()
        if theme_id in grouped:
            grouped[theme_id].append(item)
        else:
            ungrouped.append(item)
    if ungrouped:
        ordered_theme_ids.append("")
        grouped[""] = ungrouped

    blocks: list[str] = []
    for theme_id in ordered_theme_ids:
        items = grouped.get(theme_id) or []
        if not items:
            continue
        theme = theme_by_id.get(theme_id) or {}
        heading = str(theme.get("question") or "Unassigned research theme")
        scope = str(theme.get("biological_scope") or "").strip()
        rows = []
        for item in items:
            verdict = str(item.get("verdict") or "untested")
            lineage = []
            if item.get("parent_id"):
                lineage.append(f"child of {item['parent_id']}")
            if item.get("competes_with"):
                lineage.append(f"rival of {item['competes_with']}")
            if item.get("depends_on_hypotheses"):
                lineage.append(
                    "needs the result of " + ", ".join(str(value) for value in item["depends_on_hypotheses"])
                )
            lineage.append(str(item.get("origin") or "landscape_generated"))
            tiers = sorted(
                {
                    str(evidence.get("evidence_tier") or "").strip()
                    for evidence in item.get("evidence") or []
                    if isinstance(evidence, dict) and evidence.get("evidence_tier")
                }
            )
            rows.append(
                "<tr>"
                f"<td><code>{_escape(item.get('id'))}</code></td>"
                f'<td class="{_verdict_class(verdict)}">{_escape(verdict)}</td>'
                f"<td>{_escape(item.get('confidence') or '')}</td>"
                f"<td>{_escape('; '.join(lineage))}</td>"
                f"<td>{_escape(', '.join(tiers) or 'none')}</td>"
                f"<td>{_escape(item.get('claim') or '')}</td>"
                "</tr>"
            )
        blocks.extend(
            [
                '<div class="theme-block">',
                f"<h3>{_escape(heading)}</h3>",
                (
                    f'<div class="theme-meta"><code>{_escape(theme_id)}</code>'
                    + (f" &middot; {_escape(scope)}" if scope else "")
                    + " &middot; organizational theme (no verdict)</div>"
                ),
                "<table><thead><tr><th>ID</th><th>Verdict</th><th>Confidence</th>"
                "<th>Lineage</th><th>Evidence tier</th><th>Atomic claim</th></tr></thead>",
                f"<tbody>{''.join(rows)}</tbody></table></div>",
            ]
        )
    return "".join(blocks)


def _reasoning_audit_html(state: dict) -> str:
    """Render provenance and measured effort independently of the LLM narrative."""
    if not state.get("reasoning_version"):
        return ""
    from core.discovery_reasoning import scientific_progress_metrics

    metrics = scientific_progress_metrics(state)
    labels = {
        "completed_decisive_tasks": "Completed decisive analyses",
        "closed_with_evidence": "Hypotheses closed with evidence",
        "closed_inconclusive": "Hypotheses closed inconclusive",
        "new_hypotheses_after_seeding": "New hypotheses after initial seeding",
        "predictions_before_analysis": "Predictions recorded before analysis",
        "assessed_predictions": "Recorded prediction assessments",
        "executable_rival_comparisons": "Remaining executable rival comparisons",
        "analysis_attempts": "Analysis attempts",
    }
    blocks = [
        "<h2>Scientific reasoning audit</h2>",
        "<p>Retrospective consistency describes how an account fits known results. "
        "Prediction assessments use records frozen before analysis and bound to the executed methods. "
        "Both remain exploratory on these reused data; neither constitutes independent replication.</p>",
        "<table><tr><th>Measure</th><th>Count</th></tr>",
    ]
    blocks.extend(
        f"<tr><td>{_escape(label)}</td><td>{metrics[key]}</td></tr>" for key, label in labels.items()
    )
    blocks.append("</table>")
    reviews = [r for r in state.get("scientific_reviews") or [] if isinstance(r, dict)]
    complete = sum(r.get("status") == "complete" for r in reviews)
    blocks.append(
        f"<p>Independent scientific review: {complete} completed evidence packets; "
        f"{len(reviews) - complete} unavailable or interrupted. Review is selective; "
        "absence of a review does not mean validation passed.</p>"
    )
    for review in reviews:
        for assessment in review.get("assessments") or []:
            if assessment.get("severity") == "high":
                blocks.append(
                    f"<p><strong>Validity limitation ({_escape(assessment.get('hypothesis_id'))}):</strong> "
                    f"{_escape(assessment.get('issue'))}</p>"
                )
    roles = (state.get("reasoning_metrics") or {}).get("roles") or {}
    if roles:
        blocks.append(
            "<table><tr><th>Reasoning role</th><th>Calls</th><th>Aggregate seconds</th><th>Identical outputs</th></tr>"
        )
        for role, usage in sorted(roles.items()):
            blocks.append(
                f"<tr><td>{_escape(role)}</td><td>{_escape(usage.get('calls', 0))}</td>"
                f"<td>{_escape(usage.get('elapsed_s', 0))}</td>"
                f"<td>{_escape(usage.get('unchanged_outputs', 0))}</td></tr>"
            )
        blocks.append(
            "</table><p>Aggregate call time is not elapsed run time. "
            "These counts measure effort and progress, not discovery correctness.</p>"
        )
    return "".join(blocks)


def _overview_rows(state: dict, experiment_root: Path) -> list[tuple[str, str]]:
    config = state.get("config") or {}
    rounds = state.get("rounds") or []
    analyses_run = sum(len(entry.get("analyses") or []) for entry in rounds)
    usage = state.get("analysis_budget_usage") or {}
    landscape_usage = usage.get("landscape") or {}
    downstream_usage = usage.get("downstream") or {}
    hypotheses = state.get("hypotheses") or []
    verdict_counts: dict[str, int] = {}
    for item in hypotheses:
        verdict = str((item or {}).get("verdict") or "untested").lower()
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
    verdict_text = ", ".join(f"{count} {name}" for name, count in sorted(verdict_counts.items())) or "none"
    rows = [
        ("Experiment", experiment_root.name),
        ("Run ID", str(state.get("run_id") or "")),
        ("Status", str(state.get("status") or "")),
        ("Started", str(state.get("started_at") or "")),
        ("Finished", str(state.get("updated_at") or "")),
        ("Profile", str(config.get("profile") or "custom")),
        ("Rounds run", f"{len(rounds)} of {config.get('max_rounds', '?')}"),
        (
            "Landscape analyses",
            f"{landscape_usage.get('used', 0)} of "
            f"{landscape_usage.get('maximum', config.get('max_landscape_analyses', '?'))}",
        ),
        (
            "Downstream analysis calls",
            f"{downstream_usage.get('used', analyses_run)} of "
            f"{downstream_usage.get('maximum', config.get('max_react_analyses', '?'))}",
        ),
        ("Validation policy", str(config.get("validation_mode") or "strict (legacy run)")),
        ("Research themes", str(len(state.get("research_themes") or []))),
        ("Hypotheses", f"{len(hypotheses)} ({verdict_text})"),
    ]
    completion = state.get("completion")
    if isinstance(completion, dict):
        rows.append(
            (
                "Outcome",
                str(completion.get("outcome") or state.get("status") or ""),
            )
        )
        limitations = [str(item).strip() for item in completion.get("limitations") or [] if str(item).strip()]
        if limitations:
            rows.append(("Completion limitations", "; ".join(limitations)))
    goal = str(config.get("goal") or "").strip()
    if goal:
        rows.append(("Goal", goal))
    return rows


def build_discovery_report_html(run_dir: str | os.PathLike) -> Path:
    """Assemble the run's self-contained HTML report and return its path."""
    run_path = Path(run_dir).resolve()
    state_path = run_path / "state.json"
    state = _read_json(state_path) if state_path.exists() else {}
    report_md_path = run_path / "final_report.md"
    report_markdown = report_md_path.read_text(encoding="utf-8") if report_md_path.exists() else ""
    if not state and not report_markdown:
        raise FileNotFoundError(f"No discovery state or report found in {run_path}")
    experiment_root = run_path.parents[2]

    hypothesis_evidence_figures = _build_hypothesis_evidence_plates(
        run_path,
        experiment_root,
        state,
    )
    figures = _select_figures(experiment_root, state, report_markdown)
    hypothesis_figure_blocks = []
    for index, figure in enumerate(hypothesis_evidence_figures, start=1):
        embedded = _embed_image(figure["path"])
        if embedded is None:
            continue
        hypothesis_figure_blocks.append(
            '<div class="figure">'
            f'<img src="{embedded}" alt="{_escape(figure["hypothesis_id"])} evidence synthesis"/>'
            '<div class="caption">'
            f"<b>Hypothesis synthesis {index}.</b> "
            f"<code>{_escape(figure['hypothesis_id'])}</code> &middot; "
            f"verdict: {_escape(figure['verdict'])} &middot; "
            "assembled from completed registered evidence without recomputation"
            "</div></div>"
        )
    figure_blocks = []
    for index, figure in enumerate(figures, start=1):
        embedded = _embed_image(figure["path"])
        if embedded is None:
            continue
        caption_parts = [f"<b>Figure {index}.</b> <code>{_escape(figure['label'])}</code>"]
        if figure["key"] and figure["key"] not in {"plot", "path"}:
            caption_parts.append(_escape(figure["key"]))
        if figure["source_video"]:
            caption_parts.append(f"video: {_escape(Path(figure['source_video']).name)}")
        if figure["qa_status"]:
            caption_parts.append(f"QA: {_escape(figure['qa_status'])}")
        figure_blocks.append(
            '<div class="figure">'
            f'<img src="{embedded}" alt="{_escape(figure["label"])}"/>'
            f'<div class="caption">{" &middot; ".join(caption_parts)}</div>'
            "</div>"
        )

    overview_html = "".join(
        f'<tr><td class="k">{_escape(key)}</td><td>{_escape(value)}</td></tr>'
        for key, value in _overview_rows(state, experiment_root)
    )
    report_html = (
        _markdown_to_html(report_markdown) if report_markdown else "<p>No synthesis report was produced.</p>"
    )

    sections = [
        '<div class="cover">',
        "<h1>Discovery Report</h1>",
        f'<div class="subtitle">{_escape(experiment_root.name)} &middot; {_escape(state.get("run_id") or run_path.name)}</div>',
        "</div>",
        "<h2>Run overview</h2>",
        f'<table class="overview-grid">{overview_html}</table>',
        report_html,
        _reasoning_audit_html(state),
        '<h2 class="section-break">Hypothesis evidence ledger</h2>',
        _hypotheses_table(state.get("hypotheses") or [], state.get("research_themes") or []),
    ]
    recommendations = [
        r
        for r in state.get("robustness_recommendations") or []
        if isinstance(r, dict) and r.get("alternative_kind") != "none"
    ]
    if recommendations:
        sections.append(
            "<h2>Recommended validation</h2><p>These checks were recommended; they are not evidence of completed validation.</p><ul>"
        )
        for item in recommendations:
            detail = (
                item.get("rationale")
                or item.get("method")
                or item.get("covariate")
                or "Additional robustness check"
            )
            sections.append(f"<li>{_escape(item.get('hypothesis_id') or '')}: {_escape(detail)}</li>")
        sections.append("</ul>")
    if hypothesis_figure_blocks:
        sections.append('<h2 class="section-break">Hypothesis evidence synthesis</h2>')
        sections.extend(hypothesis_figure_blocks)
    if figure_blocks:
        sections.append('<h2 class="section-break">Source evidence and QA figures</h2>')
        sections.extend(figure_blocks)
    sections.append(
        '<div class="footer-note">Generated by BehaveAgent Discovery Mode from '
        f"{_escape(run_path)}. The markdown source of the synthesis section is final_report.md.</div>"
    )

    html_out = (
        '<meta charset="utf-8"/>'
        f"<title>Discovery Report &mdash; {_escape(experiment_root.name)}</title>"
        f"<style>{_PAGE_CSS}</style>"
        f"<body>{''.join(sections)}</body>"
    )
    html_path = run_path / "final_report.html"
    html_path.write_text(html_out, encoding="utf-8")
    return html_path


def render_pdf(html_path: str | os.PathLike, pdf_path: str | os.PathLike) -> Path:
    """Print an HTML report to PDF in an offscreen QtWebEngine subprocess."""
    html_file = Path(html_path).resolve()
    pdf_file = Path(pdf_path).resolve()
    env = dict(os.environ)
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    last_error = "unknown error"
    for _attempt in range(2):
        completed = subprocess.run(
            [sys.executable, "-m", "core.discovery_report", "--render-pdf", str(html_file), str(pdf_file)],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=_PDF_RENDER_TIMEOUT_S,
        )
        if completed.returncode == 0 and pdf_file.exists():
            return pdf_file
        last_error = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
    raise RuntimeError(f"PDF rendering failed: {last_error}")


def generate_discovery_report(run_dir: str | os.PathLike) -> dict:
    """Build HTML and PDF for a run; PDF failure is reported, never raised."""
    run_path = Path(run_dir).resolve()
    html_path = build_discovery_report_html(run_path)
    manifest_path = run_path / _HYPOTHESIS_EVIDENCE_DIR / _HYPOTHESIS_EVIDENCE_MANIFEST
    try:
        manifest = _read_json(manifest_path) if manifest_path.exists() else {}
    except Exception:
        logger.warning("Could not read hypothesis evidence figure manifest.", exc_info=True)
        manifest = {}
    result: dict[str, Any] = {
        "html_path": str(html_path),
        "pdf_path": None,
        "pdf_error": None,
        "hypothesis_evidence_figures": manifest.get("figures") or [],
    }
    pdf_target = Path(run_dir) / "final_report.pdf"
    try:
        result["pdf_path"] = str(render_pdf(html_path, pdf_target))
    except Exception as exc:
        logger.warning("Discovery report PDF rendering failed: %s", exc)
        result["pdf_error"] = str(exc)
    return result


def _render_pdf_subprocess(html_file: str, pdf_file: str) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import PyQt6.QtWebEngineWidgets  # noqa: F401  (must precede QApplication)
    from PyQt6.QtCore import QMarginsF, QTimer, QUrl
    from PyQt6.QtGui import QPageLayout, QPageSize
    from PyQt6.QtWebEngineWidgets import QWebEngineView
    from PyQt6.QtWidgets import QApplication

    app = QApplication(["discovery-report"])
    view = QWebEngineView()
    outcome = {"ok": False}

    def on_loaded(ok: bool) -> None:
        if not ok:
            app.quit()
            return
        layout = QPageLayout(
            QPageSize(QPageSize.PageSizeId.A4),
            QPageLayout.Orientation.Portrait,
            QMarginsF(14, 14, 14, 16),
            QPageLayout.Unit.Millimeter,
        )
        view.page().printToPdf(pdf_file, layout)

    def on_printed(_path: str, ok: bool) -> None:
        outcome["ok"] = bool(ok)
        app.quit()

    view.loadFinished.connect(on_loaded)
    view.page().pdfPrintingFinished.connect(on_printed)
    view.load(QUrl.fromLocalFile(html_file))
    QTimer.singleShot(int(_PDF_RENDER_TIMEOUT_S * 1000) - 10_000, app.quit)
    app.exec()
    return 0 if outcome["ok"] and os.path.exists(pdf_file) else 1


def _main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[0] == "--render-pdf":
        return _render_pdf_subprocess(argv[1], argv[2])
    if len(argv) != 1:
        print(
            "Usage: python -m core.discovery_report <discovery_run_dir>",
            file=sys.stderr,
        )
        return 2
    outputs = generate_discovery_report(argv[0])
    print(f"HTML: {outputs['html_path']}")
    if outputs["pdf_path"]:
        print(f"PDF:  {outputs['pdf_path']}")
    else:
        print(f"PDF rendering failed: {outputs['pdf_error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
