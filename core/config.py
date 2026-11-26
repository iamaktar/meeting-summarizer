import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

load_dotenv(override=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


class Settings:
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    USE_VERTEXAI: bool = os.getenv("USE_VERTEXAI", "true").lower() in ("1", "true", "yes")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")
    VECTOR_STORE_PATH: Path = Path(
        os.getenv("VECTOR_STORE_PATH", "./vector_store/meetings_db.json")
    )
    API_BASE_URL: str = os.getenv("API_BASE_URL", "http://localhost:8000")
    TEMP_DIR: Path = Path("./temp_uploads")


settings = Settings()
settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
settings.VECTOR_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_genai_client() -> genai.Client:
    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in environment variables.")
    if settings.USE_VERTEXAI:
        return genai.Client(vertexai=True, api_key=settings.GEMINI_API_KEY)
    return genai.Client(api_key=settings.GEMINI_API_KEY)
