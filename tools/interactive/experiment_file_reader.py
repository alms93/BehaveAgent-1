"""Reader helper for local experiment files added with Add data."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Annotated, Dict, Optional

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from core.analysis_sdk import AnalysisSDK
from core.context_budget import TOOL_CONTEXT_CHARS


def _tokenize_query(text: str | None) -> set[str]:
    tokens = {token.lower() for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text or "")}
    stop = {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "file",
        "data",
        "table",
        "paper",
        "study",
        "method",
        "methods",
        "result",
        "results",
        "analysis",
        "understand",
        "give",
        "show",
        "please",
    }
    terms = {token for token in tokens if token not in stop}
    if terms & {"track", "tracking", "tracked", "keypoint", "keypoints", "pose", "body", "parts"}:
        terms.update(
            {
                "deeplabcut",
                "deepof",
                "pose",
                "tracked",
                "tracking",
                "tagged",
                "labels",
                "body",
                "parts",
                "nose",
                "ears",
                "spine",
                "tailbase",
            }
        )
    return terms


def _clip_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n\n[... clipped ...]"


def _clean_extracted_text(text: str) -> str:
    cleaned = str(text or "").replace("\ufb01", "fi").replace("\ufb02", "fl").replace("\u00ad", "")
    cleaned = re.sub(r"([A-Za-z])-[\s\n]+([A-Za-z])", r"\1\2", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def _sentence_split(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z(])", text)
    return [part.strip() for part in parts if len(part.strip()) > 20]


_SECTION_ALIASES = {
    "abstract": {"abstract", "summary", "synopsis"},
    "introduction": {"introduction", "background"},
    "methods": {"methods", "method", "materials and methods", "experimental procedures", "method details"},
    "results": {"results", "findings"},
    "discussion": {"discussion", "conclusions", "conclusion"},
    "references": {"references", "bibliography"},
}


def _canonical_section(title: str) -> str:
    low = re.sub(r"[^a-z0-9 ]+", " ", str(title or "").lower())
    low = re.sub(r"\s+", " ", low).strip()
    low = re.sub(r"^\d+\.?\s+", "", low)
    for canonical, names in _SECTION_ALIASES.items():
        if low in names or any(low.startswith(name + " ") for name in names):
            return canonical
    return low or "body"


def _split_pages(text: str) -> list[tuple[int | None, str]]:
    matches = list(re.finditer(r"(?m)^--- page (\d+) ---\s*$", text))
    if not matches:
        return [(None, text)]
    pages: list[tuple[int | None, str]] = []
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        pages.append((int(match.group(1)), text[start:end]))
    return pages


def _metadata_or_noise_line(line: str) -> bool:
    low = line.lower().strip()
    if not low:
        return True
    if low.startswith(
        (
            "article ",
            "review ",
            "research article",
            "https://doi",
            "doi:",
            "received:",
            "accepted:",
            "check for updates",
        )
    ):
        return True
    if "@" in low or " e-mail:" in low:
        return True
    if re.fullmatch(r"[0-9\s():,;|./-]+", low):
        return True
    return False


def _looks_like_author_or_affiliation(line: str) -> bool:
    low = line.lower()
    if any(
        word in low
        for word in ("university", "institute", "department", "hospital", "school of", "laboratory")
    ):
        return True
    if len(line) < 90 and re.match(r"^[A-Z][A-Za-z-]+(?:\s+[A-Z]\.)+\s+[A-Z][A-Za-z-]+\d*$", line):
        return True
    if len(line) < 230 and line.count(",") >= 2 and re.search(r"\b[A-Z][a-z]+", line):
        return True
    if (
        len(line) < 180
        and re.search(r"\d", line)
        and ("," in line or "&" in line)
        and re.search(r"\b[A-Z][a-z]+", line)
    ):
        return True
    return False


def _page_lines(text: str) -> list[tuple[int | None, str]]:
    lines: list[tuple[int | None, str]] = []
    for page_num, page_text in _split_pages(text):
        for raw in page_text.splitlines():
            line = _clean_extracted_text(raw)
            if line:
                lines.append((page_num, line))
    return lines


def _is_known_section_heading(line: str) -> bool:
    return _canonical_section(line) in _SECTION_ALIASES


def _is_probable_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return False
    if _metadata_or_noise_line(stripped) or _looks_like_author_or_affiliation(stripped):
        return False
    if stripped.endswith((".", ",", ";", ":")):
        return False
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]*", stripped)
    if not 1 <= len(words) <= 10:
        return False
    if _is_known_section_heading(stripped):
        return True
    if re.search(r"\d", stripped):
        return False
    titleish = sum(1 for word in words if word[:1].isupper() or word.isupper())
    return titleish >= max(1, int(len(words) * 0.6))


def _document_sections(text: str) -> list[dict[str, object]]:
    sections: list[dict[str, object]] = []
    current: dict[str, object] = {
        "title": "front_matter",
        "canonical": "front_matter",
        "page": None,
        "lines": [],
    }

    def flush() -> None:
        body = "\n".join(current["lines"]).strip()
        if body:
            sections.append(
                {
                    "title": current["title"],
                    "canonical": current["canonical"],
                    "page": current["page"],
                    "text": body,
                }
            )

    for page_num, line in _page_lines(text):
        if _is_probable_heading(line):
            flush()
            current = {
                "title": line,
                "canonical": _canonical_section(line),
                "page": page_num,
                "lines": [],
            }
            continue
        current["lines"].append(line)
    flush()
    return sections


def _opening_summary_candidate(text: str) -> str | None:
    lines: list[str] = []
    for page_num, line in _page_lines(text):
        if page_num is not None and page_num > 2:
            break
        if _is_known_section_heading(line) and _canonical_section(line) == "introduction":
            break
        if _metadata_or_noise_line(line) or _looks_like_author_or_affiliation(line):
            continue
        if len(re.findall(r"[A-Za-z]{3,}", line)) < 6:
            continue
        lines.append(line)

    start_idx: int | None = None
    for idx, line in enumerate(lines):
        chunk = " ".join(lines[idx : idx + 6])
        if (
            line[:1].isupper()
            and re.search(r"[.!?]", chunk)
            and len(re.findall(r"[A-Za-z]{3,}", chunk)) >= 20
        ):
            start_idx = idx
            break
    if start_idx is None:
        return None

    candidate = re.sub(r"\s+", " ", _clean_extracted_text(" ".join(lines[start_idx:]))).strip()
    sentences = _sentence_split(candidate)
    if not sentences:
        return None

    sentence_start_idx = 0
    for idx, sentence in enumerate(sentences):
        if len(sentence.split()) >= 8 and sentence[0].isupper():
            sentence_start_idx = idx
            break
    selected: list[str] = []
    for sentence in sentences[sentence_start_idx:]:
        if re.match(
            r"^(introduction|background|methods?|results?|discussion)\b", sentence, flags=re.IGNORECASE
        ):
            break
        selected.append(sentence)
        words = len(" ".join(selected).split())
        if words >= 250 or len(selected) >= 8:
            break
    summary = re.sub(r"\s+", " ", " ".join(selected)).strip()
    return summary if len(summary.split()) >= 45 else None


def _section_for_query(
    sections: list[dict[str, object]], query: str, full_text: str
) -> tuple[str, str] | None:
    query_low = str(query or "").lower()
    target: str | None = None
    if "abstract" in query_low or "summary" in query_low:
        target = "abstract"
    elif "method" in query_low or "protocol" in query_low or "workflow" in query_low:
        target = "methods"
    elif "result" in query_low or "finding" in query_low:
        target = "results"
    elif "discussion" in query_low or "conclusion" in query_low:
        target = "discussion"
    elif "reference" in query_low or "citation" in query_low:
        target = "references"
    if not target:
        return None
    for section in sections:
        if section.get("canonical") == target:
            return str(section.get("title") or target), str(section.get("text") or "")
    if target == "abstract":
        summary = _opening_summary_candidate(full_text)
        if summary:
            return "opening summary candidate", summary
    return None


def _chunk_section(section: dict[str, object]) -> list[dict[str, object]]:
    text = re.sub(r"\s+", " ", str(section.get("text") or "")).strip()
    if not text:
        return []
    sentences = _sentence_split(text)
    chunks: list[str] = []
    if sentences:
        for idx in range(0, len(sentences), 5):
            chunks.append(" ".join(sentences[idx : idx + 5]))
    else:
        chunks = [text[idx : idx + 1800] for idx in range(0, len(text), 1600)]
    return [
        {
            "section": section.get("title") or "body",
            "canonical": section.get("canonical") or "body",
            "page": section.get("page"),
            "text": chunk,
        }
        for chunk in chunks
        if len(chunk.strip()) > 80
    ]


def _rank_document_chunks(
    sections: list[dict[str, object]], query: str, *, max_chunks: int = 8
) -> list[dict[str, object]]:
    terms = _tokenize_query(query)
    if not terms:
        return []
    chunks: list[dict[str, object]] = []
    for section in sections:
        chunks.extend(_chunk_section(section))
    ranked: list[tuple[float, int, dict[str, object]]] = []
    query_low = query.lower()
    for idx, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "")
        low = text.lower()
        score = sum(low.count(term) for term in terms)
        if query_low and query_low in low:
            score += 8
        canonical = str(chunk.get("canonical") or "")
        if canonical and canonical in terms:
            score += 3
        if score:
            ranked.append((float(score), -idx, chunk))
    ranked.sort(reverse=True)
    return [chunk for _, _, chunk in ranked[:max_chunks]]


def _format_document_digest(loaded: dict[str, object], text: str, *, max_chars: int) -> str:
    sections = _document_sections(text)
    section_lines = []
    for section in sections[:16]:
        title = str(section.get("title") or "body")
        words = len(str(section.get("text") or "").split())
        page = section.get("page")
        page_text = f", page {page}" if page else ""
        section_lines.append(f"- {title} ({words} words{page_text})")
    summary = _opening_summary_candidate(text)
    parts = [
        "## Document digest",
        f"- Extracted characters: {loaded.get('full_chars', len(text))}",
        f"- Detected sections/chunks: {len(sections)}",
    ]
    if section_lines:
        parts.append("\n### Section map\n" + "\n".join(section_lines))
    if summary:
        parts.append("\n### Opening summary candidate\n" + _clip_text(summary, min(max_chars, 4000)))
    parts.append("\nAsk a focused question to retrieve targeted excerpts from the full extracted document.")
    return "\n\n".join(parts)


def _answer_document_query(loaded: dict[str, object], query: str, *, max_chars: int) -> str:
    text = str(loaded.get("text") or "")
    sections = _document_sections(text)
    direct = _section_for_query(sections, query, text)
    if direct:
        title, section_text = direct
        return f"## {title}\n\n" + _clip_text(
            re.sub(r"\s+", " ", _clean_extracted_text(section_text)).strip(), max(4000, max_chars)
        )

    ranked = _rank_document_chunks(sections, query)
    if ranked:
        formatted = []
        for chunk in ranked:
            page = chunk.get("page")
            page_text = f", page {page}" if page else ""
            formatted.append(
                f"### {chunk.get('section') or 'body'}{page_text}\n"
                + re.sub(r"\s+", " ", str(chunk.get("text") or "")).strip()
            )
        return f"## Relevant excerpts for: {query}\n\n" + _clip_text(
            "\n\n---\n\n".join(formatted), max(4000, max_chars)
        )

    return f"## No direct excerpt match for: {query}\n\n" + _format_document_digest(
        loaded, text, max_chars=max_chars
    )


def _summarize_table(path: str, query: str | None, *, max_chars: int) -> str:
    suffix = Path(path).suffix.lower()
    sep = "\t" if suffix == ".tsv" else ","
    try:
        import pandas as pd
    except Exception as exc:
        return f"Could not inspect table structure because pandas is unavailable: {exc}"

    try:
        sample = pd.read_csv(path, sep=sep, nrows=5000)
    except Exception as exc:
        return f"Could not parse table `{os.path.basename(path)}`: {exc}"

    row_count: int | None = None
    if len(sample.columns) > 0:
        try:
            first_col = sample.columns[0]
            row_count = 0
            for chunk in pd.read_csv(path, sep=sep, usecols=[first_col], chunksize=100000):
                row_count += len(chunk)
        except Exception:
            row_count = None

    parts = [
        "## Table digest",
        f"- Rows: {row_count if row_count is not None else f'at least {len(sample)} sampled'}",
        f"- Columns: {len(sample.columns)}",
        f"- Parsed sample rows for schema: {len(sample)}",
    ]
    parts.append(
        "\n### Columns\n" + "\n".join(f"- `{col}`: {sample[col].dtype}" for col in sample.columns[:80])
    )

    if query:
        terms = _tokenize_query(query)
        matches = [str(col) for col in sample.columns if any(term in str(col).lower() for term in terms)]
        if matches:
            parts.append("\n### Columns matching query\n" + "\n".join(f"- `{col}`" for col in matches[:40]))

    missing = sample.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if not missing.empty:
        parts.append(
            "\n### Missing values in sampled rows\n"
            + "\n".join(f"- `{idx}`: {int(value)}" for idx, value in missing.head(30).items())
        )

    numeric = sample.select_dtypes(include="number")
    if not numeric.empty:
        desc = numeric.describe().round(4).transpose()
        parts.append("\n### Numeric summary from sampled rows\n" + desc.head(30).to_markdown())

    parts.append("\n### First rows\n" + sample.head(5).to_markdown(index=False))
    parts.append(
        "\nFor full calculations, use `python_repl_tool` with pandas on this file path instead of loading the whole table into chat."
    )
    return _clip_text("\n\n".join(parts), max(4000, max_chars))


def _summarize_structured_file(path: str, *, max_chars: int) -> str:
    suffix = Path(path).suffix.lower()
    if suffix != ".json":
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except Exception as exc:
        return f"Could not parse JSON `{os.path.basename(path)}`: {exc}"

    def summarize(value: object, depth: int = 0) -> object:
        if depth >= 3:
            if isinstance(value, dict):
                return f"<dict {len(value)} keys>"
            if isinstance(value, list):
                return f"<list {len(value)} items>"
            return value
        if isinstance(value, dict):
            return {str(k): summarize(v, depth + 1) for k, v in list(value.items())[:20]}
        if isinstance(value, list):
            return [summarize(v, depth + 1) for v in value[:5]]
        return value

    payload = json.dumps(summarize(data), indent=2, ensure_ascii=False)
    return _clip_text("## Structured data digest\n\n```json\n" + payload + "\n```", max(4000, max_chars))


def _abs_path(path: object) -> str | None:
    if not path:
        return None
    try:
        return os.path.abspath(os.path.expanduser(str(path)))
    except Exception:
        return None


def _available_file_options(files: list[dict[str, object]]) -> str:
    return "\n".join(
        f"- `{item.get('label')}` ({item.get('kind')}, {item.get('suffix')})" for item in files[:20]
    )


def _resolve_experiment_file_item(sdk: AnalysisSDK, file: str | None) -> dict[str, object]:
    readable_kinds = {"document", "table_data", "structured_data"}
    all_readable = [item for item in sdk.list_experiment_files() if item.get("kind") in readable_kinds]
    files = all_readable
    if file:
        query = str(file).lower()
        files = [
            item
            for item in files
            if query in str(item.get("id", "")).lower()
            or query in str(item.get("label", "")).lower()
            or query in str(item.get("path", "")).lower()
        ]
    if not files:
        if file and all_readable:
            raise KeyError(
                f"No experiment file matches {file!r}. `read_experiment_file` only reads files added via "
                "the Add data button, not artifacts created during this session. To read a file you generated "
                "in analysis, open it directly in `python_repl_tool` with its path, or use "
                "`resolve_artifact()` / `list_artifacts()`."
            )
        raise KeyError(
            "No readable experiment files are available. Use Add data to add a PDF, text, markdown, "
            "CSV/TSV, JSON/YAML, or XML file, or inspect list_data()['experiment_files']."
        )
    if len(files) > 1 and not file:
        active_data = _abs_path(sdk.analysis_data.get("active_data_path"))
        if active_data:
            active_matches = [item for item in files if _abs_path(item.get("path")) == active_data]
            if len(active_matches) == 1:
                files = active_matches
    if len(files) > 1 and not file:
        raise ValueError(
            f"Multiple readable experiment files are available; pass one id/label. Available: {[item.get('label') for item in files[:12]]}"
        )
    if len(files) > 1:
        exact = [
            item
            for item in files
            if str(item.get("id", "")).lower() == str(file).lower()
            or str(item.get("label", "")).lower() == str(file).lower()
        ]
        files = exact or files
    if len(files) > 1:
        raise ValueError(
            f"Experiment file reference is ambiguous. Matches: {[item.get('label') for item in files[:12]]}"
        )
    return files[0]


def _item_header(item: dict[str, object], *, page_count: int | None = None) -> str:
    header = [
        f"# Experiment file: {item.get('label')}",
        f"Path: `{item.get('path')}`",
    ]
    if page_count is not None:
        header.append(f"Pages: {page_count}")
    return "\n".join(header)


def _loaded_header(loaded: dict[str, object]) -> str:
    header = [
        f"# Experiment file: {loaded.get('label')}",
        f"Path: `{loaded.get('path')}`",
    ]
    if loaded.get("page_count") is not None:
        header.append(f"Pages: {loaded.get('page_count')}")
    if loaded.get("truncated"):
        header.append(
            f"Note: internal text load was clipped to {loaded.get('chars')} of {loaded.get('full_chars')} characters."
        )
    return "\n".join(header)


@tool
def read_experiment_file(
    state: Annotated[Dict, InjectedState],
    file: Optional[str] = None,
    query: Optional[str] = None,
    max_chars: int = 24000,
    start: Optional[int] = None,
) -> str:
    """Read or digest a local experiment file that was added with Add data.

    For documents, this tool builds a compact section/chunk digest from the full
    extracted text and returns targeted excerpts for focused questions. For
    CSV/TSV tables, it returns schema/statistics/sample rows rather than dumping
    the whole table. Use python_repl_tool with pandas for full-data calculations.
    Set start=0 (then use next_start) for exact bounded text pages, without
    summarization. Exact pages cannot be combined with a semantic query.
    """
    analysis_data = (state or {}).get("analysis_data", {})
    sdk = AnalysisSDK(analysis_data)
    if start is not None:
        if query:
            raise ValueError("Use either an exact start offset or a semantic query.")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive for exact pages.")
        loaded = sdk.load_experiment_file_text(
            file, start=start, max_chars=min(max_chars, TOOL_CONTEXT_CHARS)
        )
        text = loaded["text"]

        def render(count):
            end = start + count
            return json.dumps(
                {
                    "mode": "exact",
                    "start": start,
                    "next_start": end if end < loaded["full_chars"] else None,
                    "full_chars": loaded["full_chars"],
                    "text": text[:count],
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )

        # Account for JSON escaping and metadata, so context preparation does
        # not summarize this exact page a second time.
        low, high = 0, len(text)
        while low < high:
            mid = (low + high + 1) // 2
            if len(render(mid)) <= TOOL_CONTEXT_CHARS:
                low = mid
            else:
                high = mid - 1
        if text and not low:
            raise ValueError("Exact page metadata exceeds the tool context budget.")
        return render(low)
    files = sdk.list_experiment_files()
    if not files:
        return (
            "No local experiment files are available. Use the Add data button to add a PDF, "
            "text, markdown, table, JSON/YAML/XML, image, array, or other experiment file first."
        )

    try:
        item = _resolve_experiment_file_item(sdk, file)
    except ValueError as exc:
        return f"{exc}\n\nAvailable experiment files:\n{_available_file_options(files)}"
    except KeyError as exc:
        return f"{exc}\n\nAvailable experiment files:\n{_available_file_options(files)}"

    path = str(item.get("path") or "")
    suffix = str(item.get("suffix") or Path(path).suffix.lower()).lower()
    limit = max(4000, int(max_chars or 24000))

    if suffix in {".csv", ".tsv"}:
        return _item_header(item) + "\n\n" + _summarize_table(path, query, max_chars=limit)

    if suffix in {".json", ".yaml", ".yml", ".xml"}:
        structured = _summarize_structured_file(path, max_chars=limit)
        if structured:
            return _item_header(item) + "\n\n" + structured

    try:
        loaded = sdk.load_experiment_file_text(file, max_chars=None)
    except ValueError as exc:
        return f"{exc}\n\nAvailable experiment files:\n{_available_file_options(files)}"
    except KeyError as exc:
        return f"{exc}\n\nAvailable experiment files:\n{_available_file_options(files)}"

    header = _loaded_header(loaded)

    text = str(loaded.get("text") or "")
    if query:
        return header + "\n\n" + _answer_document_query(loaded, query, max_chars=limit)
    return header + "\n\n" + _format_document_digest(loaded, text, max_chars=limit)
