"""Search the literature and normalize bibliographic records for research queries."""

import logging
import os
import re
from difflib import SequenceMatcher
from html import unescape
from typing import Dict, List, Optional

import requests
from langchain_core.tools import tool

from core.runtime_settings import load_repository_config

load_repository_config()

logger = logging.getLogger(__name__)

SERPAPI_SEARCH_URL = "https://serpapi.com/search.json"
SERPAPI_TIMEOUT_SECONDS = 15
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
CROSSREF_TIMEOUT_SECONDS = 8
CROSSREF_TITLE_MATCH_MIN = 0.88
EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
EUROPE_PMC_TIMEOUT_SECONDS = 8
SCHOLAR_MIN_YEAR = 1900
SCHOLAR_MAX_YEAR = 2035
SCHOLAR_MAX_CARDS = 5
SCHOLAR_SNIPPET_MAX_CHARS = 200
SCHOLAR_OUTPUT_MAX_CHARS = 1800

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_MARKUP_RE = re.compile(r"<[^>]+>")
_TITLE_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _coerce_year(value) -> Optional[int]:
    try:
        year = int(value)
    except (TypeError, ValueError):
        return None
    return min(max(year, SCHOLAR_MIN_YEAR), SCHOLAR_MAX_YEAR)


def _normalized_title(value: str) -> str:
    return " ".join(_TITLE_TOKEN_RE.sub(" ", str(value).casefold()).split())


def _clean_abstract(value: object) -> str:
    text = _MARKUP_RE.sub(" ", unescape(str(value or "")))
    return " ".join(text.split())


def _crossref_year(item: Dict) -> Optional[int]:
    for key in ("published-print", "published-online", "published", "issued"):
        date_parts = (item.get(key) or {}).get("date-parts") or []
        if date_parts and date_parts[0]:
            return _coerce_year(date_parts[0][0])
    return None


class GoogleScholarAPI:
    """
    Robust wrapper for Google Scholar Search via SerpAPI.
    """

    def __init__(self, serp_api_key: Optional[str] = None, top_k_results: int = 10):
        self._key_override = serp_api_key
        self.top_k_results = top_k_results
        self._crossref_cache: Dict[str, Optional[Dict]] = {}

    @property
    def serp_api_key(self) -> str | None:
        # Settings can change while the agent is running.
        return self._key_override or os.environ.get("SERP_API_KEY")

    @serp_api_key.setter
    def serp_api_key(self, value: str | None) -> None:
        self._key_override = value

    def search(
        self,
        query: str,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
        sort_by_date: bool = False,
        enrich: bool = False,
        enrichment_limit: int = 3,
    ) -> List[Dict]:
        """
        Executes a Google Scholar search and returns structured result dicts.
        """
        if not self.serp_api_key:
            raise RuntimeError("SERP_API_KEY is missing. Please add it to your config.env file.")

        params = {
            "engine": "google_scholar",
            "q": query,
            "api_key": self.serp_api_key,
            "hl": "en",
            "num": min(self.top_k_results, 20),
        }
        year_start = _coerce_year(year_start)
        year_end = _coerce_year(year_end)
        if year_start is not None:
            params["as_ylo"] = year_start
        if year_end is not None:
            params["as_yhi"] = year_end
        if sort_by_date and year_start is None and year_end is None:
            params["scisbd"] = 1

        try:
            response = requests.get(SERPAPI_SEARCH_URL, params=params, timeout=SERPAPI_TIMEOUT_SECONDS)
            response.raise_for_status()
            results = response.json().get("organic_results", [])
        except requests.RequestException as exc:
            # Request exceptions can embed the complete URL, including the key.
            status = getattr(exc.response, "status_code", None)
            reason = f"HTTP {status}" if status else type(exc).__name__
            raise RuntimeError(f"SerpAPI request failed ({reason})") from None
        parsed = [self._parse_result(item) for item in results]
        if not enrich:
            return parsed
        limit = max(0, min(int(enrichment_limit), len(parsed)))
        return [self._enrich_result(item) if index < limit else item for index, item in enumerate(parsed)]

    @staticmethod
    def _parse_result(result: Dict) -> Dict:
        pub_info = result.get("publication_info") or {}
        summary = str(pub_info.get("summary") or "")
        year_match = _YEAR_RE.search(summary)
        cited_by = (result.get("inline_links") or {}).get("cited_by") or {}
        pdf_link = next(
            (
                r.get("link")
                for r in result.get("resources") or []
                if "pdf" in str(r.get("file_format") or "").lower()
            ),
            None,
        )
        return {
            "title": str(result.get("title") or ""),
            "link": str(result.get("link") or ""),
            "snippet": str(result.get("snippet") or ""),
            "authors": [a.get("name") for a in pub_info.get("authors") or [] if a.get("name")],
            "journal_info": summary.split(" - ")[1] if " - " in summary else "",
            "year": int(year_match.group(0)) if year_match else None,
            "cited_by_count": cited_by.get("total", 0),
            "cited_by_link": str(cited_by.get("link") or ""),
            "pdf_link": pdf_link,
            "metadata_source": "google_scholar",
        }

    def _enrich_result(self, result: Dict) -> Dict:
        """Add verified bibliographic metadata without making search depend on it."""
        title = str(result.get("title") or "").strip()
        if not title:
            return result
        normalized = _normalized_title(title)
        if normalized in self._crossref_cache:
            metadata = self._crossref_cache[normalized]
        else:
            metadata = self._lookup_crossref(title)
            self._crossref_cache[normalized] = metadata
        if not metadata:
            return result

        enriched = dict(result)
        enriched["metadata_source"] = (
            "google_scholar+crossref+europe_pmc"
            if metadata.get("abstract_source") == "europe_pmc"
            else "google_scholar+crossref"
        )
        enriched["doi"] = str(metadata.get("doi") or "")
        enriched["publication_type"] = str(metadata.get("publication_type") or "")
        enriched["abstract"] = str(metadata.get("abstract") or "")
        enriched["abstract_source"] = str(metadata.get("abstract_source") or "")
        enriched["pmid"] = str(metadata.get("pmid") or "")
        enriched["pmcid"] = str(metadata.get("pmcid") or "")
        if not enriched.get("authors"):
            enriched["authors"] = list(metadata.get("authors") or [])
        if not enriched.get("journal_info"):
            enriched["journal_info"] = str(metadata.get("journal_info") or "")
        if not enriched.get("year"):
            enriched["year"] = metadata.get("year")
        if enriched["doi"]:
            enriched["doi_link"] = f"https://doi.org/{enriched['doi']}"
        if not enriched.get("pdf_link") and metadata.get("pdf_link"):
            enriched["pdf_link"] = str(metadata["pdf_link"])
        return enriched

    @staticmethod
    def _lookup_crossref(title: str) -> Optional[Dict]:
        try:
            response = requests.get(
                CROSSREF_WORKS_URL,
                params={
                    "query.title": title,
                    "rows": 1,
                    "select": (
                        "DOI,title,author,container-title,published-print,"
                        "published-online,published,issued,abstract,URL,type,link"
                    ),
                },
                headers={"User-Agent": "BehaveAgent/1.0 (scientific literature metadata)"},
                timeout=CROSSREF_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            items = (response.json().get("message") or {}).get("items") or []
            if not items:
                return None
            item = items[0]
            candidate_titles = item.get("title") or []
            candidate_title = str(candidate_titles[0] if candidate_titles else "")
            similarity = SequenceMatcher(
                None, _normalized_title(title), _normalized_title(candidate_title)
            ).ratio()
            if similarity < CROSSREF_TITLE_MATCH_MIN:
                return None
            authors = []
            for author in item.get("author") or []:
                name = " ".join(part for part in (author.get("given"), author.get("family")) if part)
                if name:
                    authors.append(name)
            containers = item.get("container-title") or []
            pdf_link = next(
                (
                    link.get("URL")
                    for link in item.get("link") or []
                    if "pdf" in str(link.get("content-type") or "").lower() and link.get("URL")
                ),
                None,
            )
            abstract = _clean_abstract(item.get("abstract"))
            metadata = {
                "doi": str(item.get("DOI") or "").lower(),
                "abstract": abstract,
                "abstract_source": "crossref" if abstract else "",
                "authors": authors,
                "journal_info": str(containers[0] if containers else ""),
                "year": _crossref_year(item),
                "publication_type": str(item.get("type") or ""),
                "pdf_link": pdf_link,
                "pmid": "",
                "pmcid": "",
            }
            if not metadata["abstract"] and metadata["doi"]:
                europe_pmc = GoogleScholarAPI._lookup_europe_pmc(metadata["doi"])
                if europe_pmc:
                    metadata.update(europe_pmc)
            return metadata
        except Exception as exc:
            logger.info("Crossref enrichment unavailable for %r: %s", title, exc)
            return None

    @staticmethod
    def _lookup_europe_pmc(doi: str) -> Optional[Dict]:
        try:
            response = requests.get(
                EUROPE_PMC_SEARCH_URL,
                params={
                    "query": f"DOI:{doi}",
                    "format": "json",
                    "resultType": "core",
                },
                timeout=EUROPE_PMC_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            results = (response.json().get("resultList") or {}).get("result") or []
            if not results:
                return None
            item = results[0]
            if str(item.get("doi") or "").lower() != doi.lower():
                return None
            abstract = _clean_abstract(item.get("abstractText"))
            if not abstract:
                return None
            return {
                "abstract": abstract,
                "abstract_source": "europe_pmc",
                "pmid": str(item.get("pmid") or ""),
                "pmcid": str(item.get("pmcid") or ""),
            }
        except Exception as exc:
            logger.info("Europe PMC abstract lookup unavailable for DOI %r: %s", doi, exc)
            return None

    def run(
        self,
        query: str,
        year_start: Optional[int] = None,
        year_end: Optional[int] = None,
        sort_by_date: bool = False,
    ) -> str:
        """
        Executes a Google Scholar search and formats the top results as compact Markdown cards.
        """
        if not self.serp_api_key:
            return "❌ Error: SERP_API_KEY is missing. Please add it to your config.env file."

        try:
            results = self.search(query, year_start, year_end, sort_by_date)
        except Exception as e:
            logger.error(f"Google Scholar search failed: {e}")
            return f"❌ Error during Google Scholar search: {str(e)}"

        if not results:
            return f"No Google Scholar results found for '{query}'."

        output = f"### 📚 Scientific Literature: {query}"
        for idx, item in enumerate(results[:SCHOLAR_MAX_CARDS], 1):
            card = self._format_card(idx, item)
            if len(output) + len(card) + 1 > SCHOLAR_OUTPUT_MAX_CHARS:
                break
            output += "\n" + card
        return output

    @staticmethod
    def _format_card(idx: int, item: Dict) -> str:
        lines = [f"**{idx}. [{item['title']}]({item['link']})**"]

        meta_parts = []
        authors = item["authors"]
        if authors:
            meta_parts.append("_" + ", ".join(authors[:3]) + (" et al._" if len(authors) > 3 else "_"))
        if item["journal_info"]:
            meta_parts.append(f"**{item['journal_info']}**")
        elif item["year"]:
            meta_parts.append(str(item["year"]))
        if item["cited_by_count"]:
            meta_parts.append(f"Cited by {item['cited_by_count']}")
        if meta_parts:
            lines.append(" | ".join(meta_parts))

        snippet = item["snippet"]
        if snippet:
            if len(snippet) > SCHOLAR_SNIPPET_MAX_CHARS:
                snippet = snippet[:SCHOLAR_SNIPPET_MAX_CHARS].rstrip() + "…"
            lines.append(f"> {snippet}")

        if item["pdf_link"]:
            lines.append(f"📄 [PDF]({item['pdf_link']})")

        return "\n".join(lines)


google_scholar = GoogleScholarAPI()


@tool
def google_scholar_search(
    query: str,
    year_start: Optional[int] = None,
    year_end: Optional[int] = None,
    sort_by_date: bool = False,
) -> str:
    """Search Google Scholar for relevant scientific papers.

    Use when the user asks for references, literature context, or wants to compare
    results with published studies. Returns formatted paper cards with titles,
    authors/publication info, citation counts, search-result snippets, links, and
    PDF links when Google Scholar/SerpAPI exposes them. These snippets are useful
    evidence, but they are not guaranteed to contain the full methods/results text.

    Args:
        query: Search topic or keywords (e.g., "mouse open field anxiety behavior").
        year_start: Optional earliest publication year to include (e.g., 2020).
        year_end: Optional latest publication year to include.
        sort_by_date: Sort newest-first instead of by relevance; ignored when a
            year range is given.

    Returns:
        str: Formatted Markdown list of scientific papers with snippets, metadata, citations, and links.
    """
    return google_scholar.run(query, year_start, year_end, sort_by_date)
