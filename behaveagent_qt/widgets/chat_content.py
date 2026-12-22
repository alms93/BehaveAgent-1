"""Render message text, tables, pointing results and REPL summaries as chat HTML."""

import html
import json
import os
import re
from pathlib import Path
from string import Template
from urllib.parse import unquote

from core.message_utils import POINTING_TOOL_DETAILS_PREFIX

try:
    import markdown as markdown_lib
except Exception:
    markdown_lib = None


class ChatContentMixin:
    POINTING_TOOL_DETAILS_PREFIX = POINTING_TOOL_DETAILS_PREFIX

    def _get_chat_html(self) -> str:
        """Embed the local assets so WebEngine needs no filesystem base URL."""
        assets = Path(__file__).resolve().parents[1] / "resources" / "chat"
        page = Template((assets / "index.html").read_text(encoding="utf-8"))
        return page.substitute(
            script=(assets / "chat.js").read_text(encoding="utf-8"),
            styles=(assets / "chat.css").read_text(encoding="utf-8"),
        )

    @staticmethod
    def _fallback_markdown_to_html(text: str) -> str:
        """Convert a small Markdown subset when python-markdown is unavailable."""
        if not text:
            return ""
        text = html.escape(text)

        def convert_table(match):
            table_text = match.group(0)
            lines = [
                line.strip()
                for line in table_text.strip().split("\n")
                if line.strip() and line.strip().startswith("|")
            ]
            if len(lines) < 2:
                return table_text

            html_table = "<table>\n"
            header_line = lines[0]
            if "|" in header_line:
                cells = [cell.strip() for cell in header_line.split("|")]
                if cells and not cells[0]:
                    cells = cells[1:]
                if cells and not cells[-1]:
                    cells = cells[:-1]

                html_table += "<thead><tr>"
                for cell in cells:
                    html_table += f"<th>{cell}</th>"
                html_table += "</tr></thead>\n"

            html_table += "<tbody>\n"
            for line in lines[2:]:
                if "|" in line:
                    cells = [cell.strip() for cell in line.split("|")]
                    if cells and not cells[0]:
                        cells = cells[1:]
                    if cells and not cells[-1]:
                        cells = cells[:-1]

                    html_table += "<tr>"
                    for cell in cells:
                        html_table += f"<td>{cell}</td>"
                    html_table += "</tr>\n"
            html_table += "</tbody>\n</table>"
            return html_table

        table_pattern = r"(\|[^\n]+\|\n(?:\|[\s\-:]+\|\n)(?:\|[^\n]+\|\n?)+)"
        text = re.sub(table_pattern, convert_table, text, flags=re.MULTILINE)
        text = re.sub(r"```([\s\S]*?)```", lambda m: f"<pre><code>{m.group(1).strip()}</code></pre>", text)
        text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", text)
        text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
        text = re.sub(r"^### (.+)$", r"<h3>\1</h3>", text, flags=re.MULTILINE)
        text = re.sub(r"^## (.+)$", r"<h2>\1</h2>", text, flags=re.MULTILINE)
        text = re.sub(r"^# (.+)$", r"<h1>\1</h1>", text, flags=re.MULTILINE)
        text = text.replace("\n", "<br>\n")
        return text

    # An unclosed fence is ordinary text to Markdown. Keep escaping its HTML.
    _CODE_REGION_PATTERN = re.compile(r"```.*?```|``.*?``|`[^`\n]*`", re.DOTALL)

    @classmethod
    def _escape_non_code_segments(cls, text: str) -> str:
        """Escape HTML outside code regions; markdown escapes code content itself."""
        pieces = []
        last = 0
        for match in cls._CODE_REGION_PATTERN.finditer(text):
            pieces.append(html.escape(text[last : match.start()], quote=False))
            pieces.append(match.group(0))
            last = match.end()
        pieces.append(html.escape(text[last:], quote=False))
        return "".join(pieces)

    def _markdown_to_html(self, text: str) -> str:
        """Convert Markdown to safe HTML for chat messages."""
        if not text:
            return ""
        if markdown_lib is None:
            return self._fallback_markdown_to_html(text)
        safe_text = self._escape_non_code_segments(str(text))
        try:
            return markdown_lib.markdown(
                safe_text,
                extensions=["extra", "sane_lists", "nl2br"],
                output_format="html5",
            )
        except Exception:
            return self._fallback_markdown_to_html(text)

    _IMAGE_PATTERN = re.compile(r'<img\b[^>]*?\bsrc="([^"]*)"[^>]*>')

    def _inline_local_images(self, content_html: str) -> str:
        """Embed plots that an answer links by file path; the chat page cannot open local files."""

        def embed(match):
            source = html.unescape(match.group(1))
            if re.match(r"(?:https?|data):", source):
                return match.group(0)
            path = unquote(re.sub(r"\A(?:sandbox:|file://)", "", source))
            if not os.path.isabs(path):
                provider = getattr(self, "image_root", None)
                path = os.path.join(str((provider() if provider else None) or ""), path)
            uri = self._tool_thumbnail_data_uri(path, width=1200, height=1200)
            if not uri:
                return f"<em>Image not found: {html.escape(source)}</em>"
            return match.group(0).replace(match.group(1), uri, 1)

        return self._IMAGE_PATTERN.sub(embed, content_html)

    @staticmethod
    def _short_display_value(value, limit: int = 180) -> str:
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return f"{value:.4g}" if isinstance(value, float) else str(value)
        if isinstance(value, dict):
            value_type = value.get("type") or value.get("__type__")
            shape = value.get("shape")
            dtype = value.get("dtype")
            if value_type in {"ndarray", "array"}:
                bits = ["array"]
                if shape:
                    bits.append(f"shape={shape}")
                if dtype:
                    bits.append(f"dtype={dtype}")
                return ", ".join(bits)
            if value_type == "dataframe":
                bits = ["DataFrame"]
                if shape:
                    bits.append(f"shape={shape}")
                cols = value.get("columns")
                if isinstance(cols, list) and cols:
                    bits.append("columns=" + ", ".join(str(col) for col in cols[:8]))
                return "; ".join(bits)
            if value_type == "series":
                return f"Series shape={shape or 'unknown'}"
        if isinstance(value, (dict, list, tuple)):
            try:
                text = json.dumps(value, ensure_ascii=False, default=str)
            except Exception:
                text = str(value)
        else:
            text = str(value)
        text = " ".join(text.split())
        return text if len(text) <= limit else text[: max(0, limit - 1)].rstrip() + "…"

    def _html_table(self, headers: list[str], rows: list[list], class_name: str = "repl-memory-table") -> str:
        if not rows:
            return ""
        head = "".join(f"<th>{html.escape(str(header))}</th>" for header in headers)
        body_rows = []
        for row in rows:
            cells = "".join(f"<td>{html.escape(self._short_display_value(cell))}</td>" for cell in row)
            body_rows.append(f"<tr>{cells}</tr>")
        return (
            f"<table class='{class_name}'>"
            f"<thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table>"
        )

    def _dict_table_html(self, title: str, data: dict | None) -> str:
        if not isinstance(data, dict) or not data:
            return ""
        rows = [[key, value] for key, value in data.items()]
        return (
            "<div class='repl-memory-section'>"
            f"<h4>{html.escape(title)}</h4>"
            f"{self._html_table(['Field', 'Value'], rows)}"
            "</div>"
        )

    def _dataframe_preview_html(self, title: str, value: dict | None) -> str:
        if not isinstance(value, dict) or value.get("type") != "dataframe":
            return ""
        columns = [str(col) for col in (value.get("columns") or [])[:8]]
        head = value.get("head") or []
        if not columns and isinstance(head, list) and head and isinstance(head[0], dict):
            columns = [str(col) for col in list(head[0].keys())[:8]]
        rows = []
        if isinstance(head, list):
            for row in head[:8]:
                if isinstance(row, dict):
                    rows.append([row.get(col) for col in columns])
        shape = value.get("shape")
        note = f"<div class='repl-memory-note'>shape={html.escape(str(shape))}</div>" if shape else ""
        table = self._html_table(columns, rows) if columns and rows else ""
        return f"<div class='repl-memory-section'><h4>{html.escape(title)}</h4>{table}{note}</div>"

    def _artifact_table_html(self, artifacts) -> str:
        rows = []
        for item in list(artifacts or [])[:10]:
            if isinstance(item, dict):
                label = item.get("label") or item.get("name") or "artifact"
                path = item.get("path") or item.get("file") or item.get("url") or item
            else:
                label = os.path.basename(str(item)) or "artifact"
                path = item
            rows.append([label, path])
        if not rows:
            return ""
        body_rows = []
        for label, path in rows:
            path_text = str(path)
            onclick = html.escape(json.dumps(path_text), quote=True)
            body_rows.append(
                "<tr>"
                "<td><span class='artifact-link' "
                f"onclick='return requestRevealArtifact({onclick})' "
                "title='Show in Analysis results'>"
                f"{html.escape(str(label))}</span></td>"
                f"<td>{html.escape(self._short_display_value(path_text))}</td>"
                "</tr>"
            )
        return (
            "<div class='repl-memory-section'>"
            "<h4>Artifacts</h4>"
            "<table class='repl-memory-table'>"
            "<thead><tr><th>Name</th><th>Path</th></tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody>"
            "</table>"
            "</div>"
        )

    @staticmethod
    def _parse_pointing_tool_details(content: str) -> dict | None:
        text = str(content or "")
        marker = ChatContentMixin.POINTING_TOOL_DETAILS_PREFIX
        marker_index = text.find(marker)
        if marker_index < 0:
            return None
        payload_text = text[marker_index + len(marker) :].strip()
        if payload_text.startswith(":"):
            payload_text = payload_text[1:].strip()
        if not payload_text:
            return None
        try:
            parsed = json.loads(payload_text)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _strip_pointing_tool_details(content: str) -> str:
        text = str(content or "")
        marker = ChatContentMixin.POINTING_TOOL_DETAILS_PREFIX
        marker_index = text.find(marker)
        if marker_index < 0:
            return text
        return text[:marker_index].rstrip()

    @staticmethod
    def _pointing_rows_html(title: str, rows: list[dict], fields: list[str]) -> str:
        if not rows:
            return ""
        header = "".join(f"<th>{html.escape(field)}</th>" for field in fields)
        body_rows = []
        for row in rows[:12]:
            if not isinstance(row, dict):
                continue
            cells = []
            for field in fields:
                value = row.get(field)
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=True)
                cells.append(f"<td>{html.escape(str(value if value is not None else ''))}</td>")
            body_rows.append(f"<tr>{''.join(cells)}</tr>")
        if not body_rows:
            return ""
        return (
            "<div class='pointing-details-section'>"
            f"<h4>{html.escape(title)}</h4>"
            "<table class='pointing-details-table'>"
            f"<thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody>"
            "</table></div>"
        )

    @staticmethod
    def _pointing_tool_details_html(payload: dict | None) -> str:
        if not isinstance(payload, dict):
            return ""
        request = payload.get("request") if isinstance(payload.get("request"), dict) else {}
        artifacts = payload.get("artifacts") if isinstance(payload.get("artifacts"), dict) else {}
        request_rows = [
            ["Image path", request.get("image_path")],
            ["Resolved media", request.get("resolved_media_path")],
            ["Source type", request.get("source_type")],
            ["Frame index", request.get("frame_index")],
            ["Targets", ", ".join(str(item) for item in (request.get("targets") or []))],
            [
                "Segmentation targets",
                ", ".join(str(item) for item in (request.get("segmentation_targets") or [])),
            ],
            ["Backend", payload.get("backend")],
            ["Metadata", payload.get("metadata_path")],
        ]
        if request.get("segmentation_target"):
            request_rows.insert(6, ["Segmentation target", request.get("segmentation_target")])
        request_body = "".join(
            "<tr>"
            f"<th>{html.escape(str(label))}</th>"
            f"<td>{html.escape(str(value if value is not None else ''))}</td>"
            "</tr>"
            for label, value in request_rows
            if value not in (None, "", [])
        )
        artifact_body = "".join(
            f"<tr><th>{html.escape(str(label))}</th><td>{html.escape(str(path))}</td></tr>"
            for label, path in artifacts.items()
            if path
        )
        sections = [
            "<details class='pointing-details-card'>",
            "<summary>Prompt and output details</summary>",
            "<div class='pointing-details-section'><h4>Request</h4>"
            "<table class='pointing-details-table'><tbody>"
            f"{request_body}</tbody></table></div>",
            ChatContentMixin._pointing_rows_html(
                "Requested points",
                payload.get("points") or [],
                ["label", "requested_target", "returned_label", "x_px", "y_px", "missing"],
            ),
            ChatContentMixin._pointing_rows_html(
                "Returned points",
                payload.get("returned_points") or [],
                ["label", "matched_requested_label", "x_px", "y_px", "missing"],
            ),
            ChatContentMixin._pointing_rows_html(
                "Segmentations",
                payload.get("segmentations") or [],
                ["label", "target", "area_px", "bbox_xyxy", "quality_warning"],
            ),
        ]
        if artifact_body:
            sections.append(
                "<div class='pointing-details-section'><h4>Artifacts</h4>"
                "<table class='pointing-details-table'><tbody>"
                f"{artifact_body}</tbody></table></div>"
            )
        sections.append("</details>")
        return "".join(section for section in sections if section)

    @staticmethod
    def _parse_repl_result_memory(content: str) -> dict | None:
        text = str(content or "").strip()
        if not text.startswith("REPL_RESULT_MEMORY"):
            return None
        payload_text = text.split("\n", 1)[1].strip() if "\n" in text else ""
        if not payload_text:
            return None
        try:
            parsed = json.loads(payload_text)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None

    def _repl_result_memory_summary(self, payload: dict | None) -> str:
        if not isinstance(payload, dict):
            return ""
        parts = []
        plot_count = int(payload.get("generated_plot_count") or 0)
        published_count = len(payload.get("published_results") or [])
        stdout_fact_count = len(payload.get("stdout_facts") or [])
        if published_count:
            parts.append(f"{published_count} published result{'s' if published_count != 1 else ''}")
        if plot_count:
            parts.append(f"{plot_count} plot{'s' if plot_count != 1 else ''}")
        if stdout_fact_count:
            parts.append(f"{stdout_fact_count} logged fact{'s' if stdout_fact_count != 1 else ''}")
        return "; ".join(parts) or "Python analysis completed"

    def _repl_result_memory_html(self, payload: dict | None, artifacts=None) -> str:
        if not isinstance(payload, dict):
            return ""
        sections = [
            "<details class='repl-memory-card'>",
            "<summary class='repl-memory-title'>Analysis summary</summary>",
        ]
        summary_rows = [
            ["Status", payload.get("status", "success")],
            ["Generated plots", payload.get("generated_plot_count", 0)],
            ["Published results", len(payload.get("published_results") or [])],
        ]
        if payload.get("full_log"):
            summary_rows.append(["Full log", payload.get("full_log")])
        sections.append(
            "<div class='repl-memory-section'><h4>Run</h4>"
            + self._html_table(["Item", "Value"], summary_rows)
            + "</div>"
        )

        for result in (payload.get("published_results") or [])[:5]:
            if not isinstance(result, dict):
                continue
            title = str(result.get("title") or "Published result")
            sections.append(f"<div class='repl-memory-section'><h4>{html.escape(title)}</h4></div>")
            sections.append(self._dict_table_html("Metrics", result.get("metrics")))
            sections.append(self._dict_table_html("Facts", result.get("facts")))
            sections.append(self._dataframe_preview_html("Table Preview", result.get("table")))
            sections.append(self._dataframe_preview_html("Data Preview", result.get("data")))
            if isinstance(result.get("data"), dict) and result.get("data", {}).get("type") not in {
                "dataframe"
            }:
                sections.append(self._dict_table_html("Data", result.get("data")))
            notes = result.get("notes")
            if isinstance(notes, list) and notes:
                note_text = " ".join(str(note) for note in notes[:4])
                sections.append(f"<div class='repl-memory-note'>{html.escape(note_text)}</div>")
            sections.append(
                self._artifact_table_html(
                    result.get("artifacts", {}).get("items")
                    if isinstance(result.get("artifacts"), dict)
                    else result.get("artifacts")
                )
            )

        stdout_facts = payload.get("stdout_facts") or []
        if stdout_facts:
            rows = [[fact] for fact in stdout_facts[:10]]
            sections.append(
                "<div class='repl-memory-section'><h4>Logged Facts</h4>"
                + self._html_table(["Fact"], rows)
                + "</div>"
            )
        sections.append(self._artifact_table_html(artifacts or payload.get("artifacts")))
        sections.append("</details>")
        return "".join(part for part in sections if part)
