"""
search_web  — DuckDuckGo-powered web search (no API key required).
read_webpage — fetch and extract readable text from a URL.
"""

from __future__ import annotations

import httpx
from bs4 import BeautifulSoup

from src.tools.registry import Tool


class SearchWebTool(Tool):
    """Search the web using DuckDuckGo HTML search (no API key needed)."""

    name = "search_web"
    description = (
        "Search the web for current information. "
        "Returns a list of result titles, URLs, and snippets."
    )

    def execute(self, query: str, max_results: int = 5) -> str:
        url = "https://html.duckduckgo.com/html/"
        headers = {"User-Agent": "Mozilla/5.0 (research-agent/1.0)"}
        params = {"q": query, "kl": "us-en"}

        with httpx.Client(timeout=15, follow_redirects=True) as client:
            resp = client.post(url, data=params, headers=headers)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        results = []

        for result in soup.select(".result")[:max_results]:
            title_el = result.select_one(".result__title")
            url_el   = result.select_one(".result__url")
            snip_el  = result.select_one(".result__snippet")

            title   = title_el.get_text(strip=True) if title_el else "No title"
            href    = url_el.get_text(strip=True)   if url_el   else ""
            snippet = snip_el.get_text(strip=True)  if snip_el  else ""

            results.append(f"[{title}]({href})\n{snippet}")

        if not results:
            return "No results found."

        return "\n\n".join(results)

    def _parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query string.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (1-10).",
                    "default": 5,
                },
            },
            "required": ["query"],
        }


class ReadWebpageTool(Tool):
    """Fetch a URL and return its readable text content."""

    name = "read_webpage"
    description = (
        "Fetch the content of a webpage and return its main text. "
        "Use this to read articles, docs, or any URL found in search results."
    )

    MAX_CHARS = 8_000

    def execute(self, url: str) -> str:
        headers = {"User-Agent": "Mozilla/5.0 (research-agent/1.0)"}

        with httpx.Client(timeout=20, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        clean = "\n".join(lines)

        if len(clean) > self.MAX_CHARS:
            clean = clean[:self.MAX_CHARS] + "\n… [truncated]"

        return clean or "Could not extract text from this page."

    def _parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full URL of the webpage to read.",
                }
            },
            "required": ["url"],
        }