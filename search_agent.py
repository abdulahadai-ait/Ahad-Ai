
import logging
from ddgs import DDGS

logger = logging.getLogger("AhadAI.Search")


def search_web(query: str, freshness: str = "all") -> str:
    """Search DuckDuckGo for current or historical information."""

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
    timelimit = timelimit_map.get(freshness)

    news_words = [
        "news", "latest news", "breaking news",
        "headlines", "اخبار", "تازہ خبریں",
        "آج کی خبریں",
    ]

    is_news = any(
        word in query.lower() for word in news_words
    )

    try:
        with DDGS(timeout=20) as ddgs:

            if is_news:
                results = list(
                    ddgs.news(
                        query,
                        timelimit=timelimit,
                        max_results=6,
                    )
                )
            else:
                results = list(
                    ddgs.text(
                        query,
                        timelimit=timelimit,
                        max_results=6,
                    )
                )

            # Fallback search without date restriction
            if not results and timelimit is not None:
                results = list(
                    ddgs.text(
                        query,
                        max_results=6,
                    )
                )

        if not results:
            return "No search results found."

        formatted_results = []

        for item in results:
            title = item.get("title") or "No title"

            url = (
                item.get("url")
                or item.get("href")
                or "No link"
            )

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

        return (
            "SEARCH_ERROR: Web search is currently unavailable."
        )
