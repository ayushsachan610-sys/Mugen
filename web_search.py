"""
Server-side web search client for Mugen: Nightfall Archive.
Uses Python's standard library so zero external packages are required.
Supports Tavily Search (TAVILY_API_KEY) and Brave Search (BRAVE_SEARCH_API_KEY).
Search credentials remain strictly on the server and are never sent to the browser.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REQUEST_TIMEOUT_SECONDS = 15


def get_web_search_status() -> Dict[str, Any]:
    """Return non-secret configuration status for live web search."""
    if os.environ.get("TAVILY_API_KEY", "").strip():
        return {"configured": True, "provider": "tavily"}
    if os.environ.get("BRAVE_SEARCH_API_KEY", "").strip():
        return {"configured": True, "provider": "brave"}
    return {"configured": False, "provider": None}


def _safe_http_url(raw_url: Any) -> Optional[str]:
    url = str(raw_url or "").strip()
    if url.startswith("https://") or url.startswith("http://"):
        return url
    return None


def _search_tavily(api_key: str, query: str, max_results: int) -> Dict[str, Any]:
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": "basic",
        "max_results": max_results,
        "include_answer": False,
        "include_raw_content": False,
    }
    req = Request(
        "https://api.tavily.com/search",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {
            "attempted": True,
            "ok": False,
            "provider": "tavily",
            "results": [],
            "error": f"Tavily search returned HTTP {exc.code}: {body[:180]}",
        }
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {
            "attempted": True,
            "ok": False,
            "provider": "tavily",
            "results": [],
            "error": f"Tavily search request failed: {exc}",
        }

    cleaned: List[Dict[str, Optional[str]]] = []
    for item in data.get("results") or []:
        safe_url = _safe_http_url(item.get("url"))
        if not safe_url:
            continue
        title = str(item.get("title") or safe_url).strip()
        snippet = str(item.get("content") or "").strip()
        pub_date = item.get("published_date")
        pub_str = str(pub_date).strip() if pub_date else None
        cleaned.append(
            {
                "title": title[:160],
                "url": safe_url,
                "published_date": pub_str,
                "snippet": snippet[:450],
            }
        )
        if len(cleaned) >= max_results:
            break

    return {
        "attempted": True,
        "ok": True,
        "provider": "tavily",
        "results": cleaned,
        "error": None,
    }


def _search_brave(api_key: str, query: str, max_results: int) -> Dict[str, Any]:
    params = urlencode({"q": query, "count": max_results})
    url = f"https://api.search.brave.com/res/v1/web/search?{params}"
    req = Request(
        url,
        method="GET",
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": api_key,
        },
    )
    try:
        with urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return {
            "attempted": True,
            "ok": False,
            "provider": "brave",
            "results": [],
            "error": f"Brave search returned HTTP {exc.code}: {body[:180]}",
        }
    except (URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {
            "attempted": True,
            "ok": False,
            "provider": "brave",
            "results": [],
            "error": f"Brave search request failed: {exc}",
        }

    cleaned: List[Dict[str, Optional[str]]] = []
    web_block = (data.get("web") or {}).get("results") or []
    for item in web_block:
        safe_url = _safe_http_url(item.get("url"))
        if not safe_url:
            continue
        title = str(item.get("title") or safe_url).strip()
        snippet = str(item.get("description") or "").strip()
        pub_date = item.get("page_age") or item.get("age")
        pub_str = str(pub_date).strip() if pub_date else None
        cleaned.append(
            {
                "title": title[:160],
                "url": safe_url,
                "published_date": pub_str,
                "snippet": snippet[:450],
            }
        )
        if len(cleaned) >= max_results:
            break

    return {
        "attempted": True,
        "ok": True,
        "provider": "brave",
        "results": cleaned,
        "error": None,
    }


def search_web(query: str, max_results: int = 4) -> Dict[str, Any]:
    """
    Execute a live web search via the configured server-side search provider.
    Never fakes results when unconfigured.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        return {
            "attempted": False,
            "ok": False,
            "provider": None,
            "results": [],
            "error": "Search query is empty.",
        }

    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
    if tavily_key:
        return _search_tavily(tavily_key, cleaned_query, max_results=max_results)

    brave_key = os.environ.get("BRAVE_SEARCH_API_KEY", "").strip()
    if brave_key:
        return _search_brave(brave_key, cleaned_query, max_results=max_results)

    return {
        "attempted": False,
        "ok": False,
        "provider": None,
        "results": [],
        "error": "No server-side web search API key is configured.",
    }
