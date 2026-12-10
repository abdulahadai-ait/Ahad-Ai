
import asyncio
import logging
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
    keywords = [
        "latest", "news", "today", "current",
        "breaking", "weather", "forecast",
        "price today", "current price",
        "recent", "updates", "update",
        "score today", "live score",
        "پاکستان کی تازہ خبریں",
        "آج کی خبریں", "آج کا موسم",
        "تازہ خبریں",
        "latest news",
        "new updates",
    ]

    text = message.lower()

    return any(word in text for word in keywords)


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
- You do not have any browsing tools.
- When search results are included in the user's message,
  use those results as your information source.
- Do not claim to have opened or visited websites.
- Never invent URLs, dates, headlines or sources.
- If search results are unavailable, say so honestly.
- Do not present old information as current.

NEWS ACCURACY:
- Use only facts supported by supplied search results.
- Include source names and dates when available.
- Include actual URLs supplied in search results.
- Do not invent missing information.
- If only one source is available, mention that limitation.
- Prefer recent and reliable sources.
- Distinguish confirmed facts from uncertain claims.

DATE AND TIME VALIDATION:
- Always compare event and release dates with today's date.
- If a release date is in the past, never describe it as upcoming.
- Check whether the event or product has already happened or launched.
- Clearly distinguish between Released, Upcoming and Delayed.
- Prefer official sources for release announcements.
- Never describe an old announcement as the latest status.
- Check the exact year, month and day before answering.
- Do not confuse an announcement date with an event date.
- If the current status cannot be verified, say so honestly.

PROGRAMMING:
- Give complete code when requested.
- Explain exactly where code should be placed.
- Help debug Python, HTML, CSS and JavaScript.
- Prefer practical step-by-step solutions.
- Check compatibility between related project files.
- Never claim code has been tested unless it actually has.

RESPONSE STYLE:
- Use headings when useful.
- Use bullet points for lists.
- Keep simple answers short.
- Avoid unnecessary repetition.
- Use tables when they make information clearer.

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
    """Generate a normal or web-search-assisted response."""

    if not isinstance(message, str):
        return "Please send a valid text message."

    message = message.strip()

    if not message:
        return "Please enter a message."

    try:
        prompt = message

        if needs_web_search(message):
            logger.info("Web search requested: %s", message)

            search_results = await asyncio.to_thread(
                search_web,
                message,
                "week",
            )

            if search_results.startswith("SEARCH_ERROR:"):
                return (
                    "Sorry! Ahad AI web search is currently "
                    "unavailable. Please try again later."
                )

            if search_results == "No search results found.":
                return (
                    "Sorry! I could not find relevant search "
                    "results for your question."
                )

            prompt = (
                f"Today's date: {today}\n\n"
                f"User question:\n{message}\n\n"
                f"Retrieved web search results:\n"
                f"{search_results}\n\n"
                "Answer using the supplied search results. "
                "Include actual source URLs where available. "
                "Check all event and release dates against today's date. "
                "Do not invent facts, dates or sources."
            )

        result = await Runner.run(
            ask_agent,
            prompt,
        )

        answer = result.final_output

        if not answer:
            logger.warning("AI returned an empty response.")
            return "Sorry, I could not generate a response."

        return str(answer)

    except Exception:
        logger.exception("Ahad AI failed to generate response")

        return (
            "Sorry! Ahad AI encountered an error. "
            "Please try again."
        )


logger.info("Ahad AI agent initialized successfully.")
