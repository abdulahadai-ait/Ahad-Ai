
import logging

from agents import function_tool
from ddgs import DDGS

logger = logging.getLogger("AhadAI.Search")


@function_tool
def search_web(
    query: str,
    freshness: str = "week"
) -> str:
    """
    Search the web for news and information.

    freshness:
    day, week, month, all
    """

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
        "news",
        "latest",
        "today",
        "current",
        "breaking",
        "update",
        "released",
    ]

    is_news = any(
        word in query.lower()
        for word in news_words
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

            # Fallback search
            if not results:
                results = list(
                    ddgs.text(
                        query,
                        max_results=5,
                    )
                )

        if not results:
            return "No search results found."

        formatted_results = []

        for item in results:

            title = item.get("title") or "No title"

            url = (
                item.get("href")
                or item.get("url")
                or "No link"
            )

            description = (
                item.get("body")
                or item.get("snippet")
                or "No description"
            )

            date = item.get("date") or "Unknown"

            formatted_results.append(
                f"Title: {title}\n"
                f"Date: {date}\n"
                f"URL: {url}\n"
                f"Description: {description}"
            )

        return "\n\n---\n\n".join(formatted_results)

    except Exception:
        logger.exception("DuckDuckGo search failed")

        return (
            "Web search is currently unavailable. "
            "Please try again later."
        )
