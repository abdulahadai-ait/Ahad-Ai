
import logging
from ddgs import DDGS

logger = logging.getLogger("AhadAI.Search")


def search_web(query: str, freshness: str = "week") -> str:
    """Search DuckDuckGo for web pages or recent news."""

    query = query.strip()

    if not query:
        return "Please provide a search query."

    timelimit_map = {
        "day": "d",
        "week": "w",
        "month": "m",
        "all": None,
    }

    freshness = freshness.lower().strip()
    timelimit = timelimit_map.get(freshness, "w")

    news_words = [
        "news", "latest", "today", "current",
        "breaking", "update", "updates",
        "اخبار", "تازہ خبریں",
    ]

    is_news = any(
        word in query.lower() for word in news_words
    )

    try:
        with DDGS(timeout=15) as ddgs:

            if is_news:
                results = list(
                    ddgs.news(
                        query,
                        timelimit=timelimit,
                        max_results=5,
                    )
                )
            else:
                results = list(
                    ddgs.text(
                        query,
                        timelimit=timelimit,
                        max_results=5,
                    )
                )

            if not results:
                results = list(
                    ddgs.text(query, max_results=5)
                )

        if not results:
            return "No search results found."

        formatted_results = []

        for item in results:
            title = item.get("title") or "No title"
            url = item.get("url") or item.get("href") or "No link"
            description = (
                item.get("body")
                or item.get("snippet")
                or "No description"
            )
            date = item.get("date") or "Unknown"
            source = item.get("source") or "Unknown"

            formatted_results.append(
                f"Title: {title}\n"
                f"Source: {source}\n"
                f"Date: {date}\n"
                f"URL: {url}\n"
                f"Description: {description}"
            )

        return "\n\n---\n\n".join(formatted_results)

    except Exception:
        logger.exception("DuckDuckGo search failed")
        return "SEARCH_ERROR: Web search is currently unavailable."
