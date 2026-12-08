import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
)

# =====================================
# AHAD AI - LLM CONFIGURATION
# =====================================

logger = logging.getLogger("AhadAI.LLM")

# Load project .env
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Disable SDK tracing
set_tracing_disabled(True)

# Groq settings
API_KEY = (
    os.getenv("GROQ_API_KEY")
    or os.getenv("API_KEY")
)

BASE_URL = os.getenv(
    "BASE_URL",
    "https://api.groq.com/openai/v1"
).strip()

MODEL_NAME = os.getenv(
    "MODEL_NAME",
    "llama-3.3-70b-versatile"
).strip()

# Validate settings
if not API_KEY:
    raise ValueError(
        "Groq API key missing! Add GROQ_API_KEY to .env"
    )

if not BASE_URL.startswith("https://"):
    raise ValueError("BASE_URL must start with https://")

if not MODEL_NAME:
    raise ValueError("MODEL_NAME is missing.")

# Create API client
client = AsyncOpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
    timeout=60.0,
    max_retries=2,
)

# Create model
model = OpenAIChatCompletionsModel(
    model=MODEL_NAME,
    openai_client=client,
)

logger.info("Ahad AI LLM initialized.")
logger.info("Provider: Groq")
logger.info("Model: %s", MODEL_NAME)


async def test_connection():
    """Test the actual Groq API connection."""

    try:
        response = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with: Ahad AI is working!"
                }
            ],
            max_tokens=50,
            temperature=0.2,
        )

        return response.choices[0].message.content

    except Exception:
        logger.exception("Groq connection test failed")
        raise


async def close_client():
    """Close the Groq API client."""

    await client.close()
