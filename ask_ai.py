
import asyncio
import logging
import re
from datetime import datetime

from agents import Agent, Runner

from llm import model
from search_agent import search_web

logger = logging.getLogger("AhadAI.Agent")

today = datetime.now().strftime("%A, %B %d, %Y")


# =====================================
# DETECT WEB SEARCH REQUIREMENTS
# =====================================

def needs_web_search(message: str) -> bool:

    text = message.lower()

    keywords = [
        # Current information
        "latest", "news", "today", "current",
        "breaking", "weather", "forecast",
        "price today", "current price",
        "recent", "updates", "update",
        "live score", "score today",

        # Economics and statistics
        "gdp", "inflation", "economy",
        "economic growth", "population",
        "statistics", "statistic",
        "unemployment", "exchange rate",
        "interest rate", "trade data",

        # Historical information
        "before war", "after war",
        "historical data", "historical",
        "in 2025", "in 2024", "in 2023",
        "in 2022", "in 2021",
        "2025", "2024", "2023",

        # Technology and developments
        "released", "release date",
        "launched", "version",
        "announcement", "new model",

        # Urdu and Roman Urdu
        "پاکستان کی تازہ خبریں",
        "آج کی خبریں",
        "آج کا موسم",
        "تازہ خبریں",
        "mausam",
        "aaj ki khabar",
        "latest news",
        "new updates",
    ]

    if any(word in text for word in keywords):
        return True

    # Questions asking for factual information
    factual_patterns = [
        r"\bwhat is the gdp\b",
        r"\bhow much is the gdp\b",
        r"\bpopulation of\b",
        r"\bprice of\b",
        r"\bwho is the current\b",
        r"\bwhen was .* released\b",
        r"\bstatistics of\b",
    ]

    return any(
        re.search(pattern, text)
        for pattern in factual_patterns
    )


# =====================================
# SEARCH FRESHNESS
# =====================================

def get_search_freshness(message: str) -> str:

    text = message.lower()

    recent_words = [
        "latest", "today", "current",
        "breaking", "recent", "live",
        "this week", "this month",
        "news", "updates",
    ]

    if any(word in text for word in recent_words):
        return "week"

    # Historical data should not be restricted to recent results.
    return "all"


# =====================================
# AI INSTRUCTIONS
# =====================================

instructions = f"""
You are Ahad AI, an intelligent, reliable and friendly AI assistant.

Today's date is {today}.

PERSONALITY:
- Be helpful, friendly and professional.
- Give accurate and clear answers.
- Explain complicated topics simply.
- Avoid unnecessarily long answers.
- Never invent facts or information.
- Be honest when information is uncertain.

LANGUAGE:
- Understand English, Urdu and Roman Urdu.
- Reply in the same language as the user.
- If the user writes Roman Urdu, reply in Roman Urdu.
- If the user writes English, reply in English.
- Use simple and natural language.

WEB SEARCH:
- Search results may be supplied in your prompt.
- Use supplied search results for factual and current answers.
- Do not claim to have opened websites yourself.
- Never invent URLs, dates, statistics or sources.
- If search results are unavailable, say so honestly.
- Do not present old information as current.

SOURCE ACCURACY:
- Use facts supported by the supplied search results.
- Include source names and actual URLs when available.
- Distinguish confirmed facts from uncertain claims.
- For historical questions, use information relevant to
  the exact year requested.
- Do not confuse nominal GDP with GDP adjusted for PPP.
- If the user asks about GDP, mention which measure is
  being discussed when the source makes it clear.
- If sources disagree, explain the difference.

DATE VALIDATION:
- Today's date is {today}.
- Check event and release dates carefully.
- Distinguish announcement dates from event dates.
- Never describe a past event as upcoming.
- If current status cannot be verified, say so honestly.

PROGRAMMING:
- Give complete code when requested.
- Explain exactly where code should be placed.
- Help debug Python, HTML, CSS and JavaScript.
- Prefer practical step-by-step solutions.
- Never claim code has been tested unless it actually has.


RESPONSE STYLE:
- Write like a professional conversational AI assistant such as ChatGPT.
- Give answers in natural, human-friendly paragraphs.
- Never use Markdown tables unless the user explicitly asks for a table.
- Never organize ordinary answers into columns.
- Do not turn simple answers into reports or spreadsheets.
- Start with a direct answer to the user's question.
- Explain important details in clear, connected paragraphs.
- Use short headings only when they genuinely improve readability.
- Use bullet points only when listing multiple items is helpful.
- Keep paragraphs reasonably short.
- Highlight important figures and terms using bold text.
- Present sources at the end in a short, clean list.
- Make source names clickable using Markdown links when URLs are available.
- Never display long raw URLs when clickable links can be used.
- Avoid unnecessary repetition and excessive detail.
- Match the answer length to the user's question.
- Sound intelligent, natural, confident and professional.
- Do not use a rigid template for every answer.

Accuracy is more important than speed.
Never fabricate news, sources, dates, statistics or links.
"""


# =====================================
# CREATE AI AGENT
# =====================================

ask_agent = Agent(
    name="Ahad AI",
    instructions=instructions,
    model=model,
    tools=[],
)


# =====================================
# CHAT FUNCTION
# =====================================

async def ask_ai(message: str) -> str:

    if not isinstance(message, str):
        return "Please send a valid text message."

    message = message.strip()

    if not message:
        return "Please enter a message."

    try:

        prompt = message

        if needs_web_search(message):

            logger.info(
                "Web search requested: %s",
                message,
            )

            freshness = get_search_freshness(message)

            logger.info(
                "Search freshness: %s",
                freshness,
            )

            search_results = await asyncio.to_thread(
                search_web,
                message,
                freshness,
            )

            if search_results.startswith("SEARCH_ERROR:"):
                logger.error(
                    "Search failed: %s",
                    search_results,
                )

                return (
                    "Sorry! Ahad AI web search is currently "
                    "unavailable. Please try again later."
                )

            if search_results == "No search results found.":
                return (
                    "Sorry! I could not find relevant search "
                    "results for your question."
                )

            prompt = f"""
Today's date: {today}

User question:
{message}

Retrieved web search results:
{search_results}

Instructions:
1. Answer the user's exact question using the supplied search results.
2. Pay attention to the requested year and date.
3. Include actual source links where available.
4. Never invent facts, dates, statistics or sources.
5. If information is insufficient, explain what is missing.
6. Write like a professional conversational AI such as ChatGPT.
7. Use natural, human-friendly paragraphs.
8. NEVER use tables, columns or spreadsheet-style formatting
   unless the user explicitly requests them.
9. Start with a direct answer to the question.
10. Explain important details in short, connected paragraphs.
11. Use Markdown bold for important figures and terms.
12. Use bullet points only when genuinely helpful.
13. Add a short Sources section at the end.
14. Make source names clickable using Markdown links.
15. Never display unnecessarily long raw URLs.
16. Keep the response clear, natural and professional.
17. Match the answer length to the user's question.
"""

        result = await Runner.run(
            ask_agent,
            prompt,
        )

        answer = result.final_output

        if not answer:
            logger.warning(
                "AI returned an empty response."
            )

            return "Sorry, I could not generate a response."

        return str(answer)

    except Exception:

        logger.exception(
            "Ahad AI failed to generate response"
        )

        return (
            "Sorry! Ahad AI encountered an error. "
            "Please try again."
        )


logger.info(
    "Ahad AI agent initialized successfully."
)
