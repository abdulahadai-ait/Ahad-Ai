
import logging
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

logger = logging.getLogger("AhadAI.ImageGeneration")

STABILITY_ENDPOINT = "https://api.stability.ai/v2beta/stable-image/generate/core"

# Vercel deployment uses writable temporary storage.
# Local development continues to use the project folder.
if os.getenv("VERCEL"):
    GENERATED_DIR = Path("/tmp") / "generated_images"
else:
    GENERATED_DIR = BASE_DIR / "generated_images"

GENERATED_DIR.mkdir(parents=True, exist_ok=True)


class ImageGenerationError(Exception):
    """Raised when Stability AI image generation fails."""


@dataclass
class GeneratedImage:
    filename: str
    prompt: str


_IMAGE_WORDS = (
    r"(?:image|images|img|imgs|picture|pictures|pic|pics|"
    r"photo|photos|photograph|artwork|illustration|wallpaper|"
    r"logo|portrait|drawing|sketch|sticker|tasveer|tasvir|تصویر|عکس)"
)

_ENGLISH_ACTION = r"(?:generate|create|make|draw|paint|render|design|illustrate)"

_ROMAN_ACTION = (
    r"(?:bana(?:\s*(?:do|dijiye)|o|ye)?|bna(?:\s*(?:do|dijiye)|o)?|"
    r"tayyar\s+kar(?:o|do)?|create\s+kar(?:o|do)?|بناؤ|بناو|بنائیں|بنا\s*دو)"
)


def is_image_generation_request(message: str) -> bool:
    text = (message or "").strip().lower()
    if not text:
        return False

    patterns = [
        rf"\b{_ENGLISH_ACTION}\b.{{0,120}}\b{_IMAGE_WORDS}\b",
        rf"\b{_IMAGE_WORDS}\b.{{0,120}}\b{_ENGLISH_ACTION}\b",
        rf"\b{_IMAGE_WORDS}\b.{{0,160}}\b{_ROMAN_ACTION}\b",
        rf"\b{_ROMAN_ACTION}\b.{{0,160}}\b{_IMAGE_WORDS}\b",
        r"\b(?:draw|paint|illustrate|render)\b.{1,120}",
    ]
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


async def generate_image(prompt: str) -> GeneratedImage:
    api_key = os.getenv("STABILITY_API_KEY", "").strip()
    if not api_key:
        raise ImageGenerationError(
            "STABILITY_API_KEY .env file mein set nahi hai. "
            "Stability AI API key add karke server restart karein."
        )

    prompt = (prompt or "").strip()
    if not prompt:
        raise ImageGenerationError("Image prompt khali hai.")
    if len(prompt) > 10000:
        raise ImageGenerationError("Image prompt 10,000 characters se chhota rakhein.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "image/*",
    }

    form_data = {
        "prompt": (None, prompt),
        "aspect_ratio": (None, "1:1"),
        "output_format": (None, "png"),
    }

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=20.0)
        ) as client:
            response = await client.post(
                STABILITY_ENDPOINT,
                headers=headers,
                files=form_data,
            )

        if response.status_code != 200:
            detail = response.text[:1200]

            if response.status_code == 401:
                detail = "Stability AI API key invalid hai (401 Unauthorized)."
            elif response.status_code == 402:
                detail = "Stability AI account mein credits nahi hain (402 Payment Required)."
            elif response.status_code == 403:
                detail = "Stability AI ne is prompt ko content policy ke tehat block kiya (403)."
            elif response.status_code == 429:
                detail = "Stability AI rate limit reached. Thori dair baad dobara try karein."

            raise ImageGenerationError(
                f"Stability AI error {response.status_code}: {detail}"
            )

        content_type = response.headers.get("content-type", "").lower()
        image_bytes = response.content

        if not content_type.startswith("image/") or not image_bytes:
            raise ImageGenerationError(
                "Stability AI se valid image response nahi mili. Dobara try karein."
            )

        filename = f"{uuid.uuid4().hex}.png"
        output_path = GENERATED_DIR / filename
        output_path.write_bytes(image_bytes)

        logger.info("Image generated successfully: %s", filename)

        return GeneratedImage(filename=filename, prompt=prompt)

    except httpx.TimeoutException as exc:
        logger.exception("Stability AI request timed out")
        raise ImageGenerationError(
            "Image generation mein timeout ho gaya. Dobara try karein."
        ) from exc

    except httpx.HTTPError as exc:
        logger.exception("Stability AI network error")
        raise ImageGenerationError(
            "Stability AI se connection nahi ho saka. Internet connection check karein."
        ) from exc
