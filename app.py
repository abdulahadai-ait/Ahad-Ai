import logging
from pathlib import Path
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ask_ai import ask_ai
from image_gen import (
    GENERATED_DIR,
    ImageGenerationError,
    generate_image,
    is_image_generation_request,
)
from llm import close_client


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("AhadAI.API")


# =====================================
# APPLICATION LIFESPAN
# =====================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Ahad AI server starting...")
    yield
    logger.info("Ahad AI server shutting down...")
    try:
        await close_client()
        logger.info("AI client closed successfully.")
    except Exception:
        logger.exception("Error while closing AI client.")


# =====================================
# FASTAPI APP
# =====================================

app = FastAPI(
    title="Ahad AI",
    description="Advanced AI Assistant powered by Groq and Stability AI",
    version="3.1.0",
    lifespan=lifespan,
)


# =====================================
# REQUEST MODEL
# =====================================

class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Message for Ahad AI",
    )


# =====================================
# HOME ROUTE
# =====================================

@app.get("/")
async def home():
    index_file = BASE_DIR / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="index.html not found")
    return FileResponse(path=index_file, media_type="text/html")


# =====================================
# CHAT ROUTE
# =====================================

@app.post("/chat")
async def chat(request: ChatRequest):
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    logger.info("New chat request received.")

    # Image requests are handled by Stability AI.
    # All ordinary messages continue through the existing Groq ask_ai function.
    if is_image_generation_request(message):
        logger.info("Image-generation request detected.")
        try:
            generated = await generate_image(message)
            return {
                "success": True,
                "reply": "Bilkul! Tumhari image generate ho gayi hai.",
                "image_url": f"/generated/{generated.filename}",
                "assistant": "Ahad AI",
            }
        except ImageGenerationError as exc:
            logger.warning("Image generation failed: %s", exc)
            raise HTTPException(status_code=502, detail=str(exc))
        except Exception:
            logger.exception("Unexpected image-generation error")
            raise HTTPException(
                status_code=500,
                detail="Image generate karte waqt unexpected error aa gaya.",
            )

    # Existing Groq chatbot behavior remains unchanged.
    try:
        reply = await ask_ai(message)
        return {
            "success": True,
            "reply": reply,
            "assistant": "Ahad AI",
        }
    except Exception:
        logger.exception("Chat API error")
        raise HTTPException(
            status_code=500,
            detail="Ahad AI is temporarily unavailable.",
        )


# =====================================
# GENERATED IMAGE ROUTE
# =====================================

@app.get("/generated/{filename}")
async def get_generated_image(filename: str):
    # Only serve generated PNG files; do not accept arbitrary filesystem paths.
    if not filename.endswith(".png") or Path(filename).name != filename:
        raise HTTPException(status_code=404, detail="Image not found.")

    image_file = GENERATED_DIR / filename
    if not image_file.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")

    return FileResponse(
        path=image_file,
        media_type="image/png",
    )


# =====================================
# HEALTH CHECK
# =====================================

@app.get("/health")
async def health():
    return {
        "status": "online",
        "assistant": "Ahad AI",
        "version": "3.1.0",
    }


# =====================================
# SERVER INFORMATION
# =====================================

@app.get("/info")
async def info():
    return {
        "name": "Ahad AI",
        "version": "3.1.0",
        "framework": "FastAPI",
        "status": "running",
        "image_generation": "Stability AI Stable Image Core",
    }
