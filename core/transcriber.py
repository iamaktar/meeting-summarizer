import logging
import time
from pathlib import Path
from typing import List
from core.config import get_genai_client, settings

logger = logging.getLogger(__name__)

SUPPORTED_MEDIA = {".mp3", ".wav", ".mp4", ".m4a"}


def transcribe_file(file_path: Path) -> str:
    """Reads raw .txt transcripts or transcribes audio/video via Gemini Files API."""
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        return file_path.read_text(encoding="utf-8", errors="ignore").strip()

    if suffix not in SUPPORTED_MEDIA:
        raise ValueError(f"Unsupported file format: {suffix}")

    client = get_genai_client()
    logger.info("Uploading %s to Gemini Files API for transcription...", file_path.name)
    uploaded = client.files.upload(file=str(file_path))

    try:
        while uploaded.state and uploaded.state.name == "PROCESSING":
            logger.info("Waiting for media processing (%s)...", uploaded.name)
            time.sleep(2)
            uploaded = client.files.get(name=uploaded.name)

        if uploaded.state and uploaded.state.name == "FAILED":
            raise RuntimeError(f"Gemini file processing failed for {file_path.name}")

        prompt = (
            "Generate a verbatim, accurate transcript of this meeting recording. "
            "Identify distinct speakers (use their actual names if mentioned, otherwise Speaker 1, Speaker 2, etc.) "
            "and include timestamps in [MM:SS] format at speaker turns. "
            "Return ONLY the transcript text with no preamble or commentary."
        )

        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=[uploaded, prompt],
        )
        return (response.text or "").strip()
    finally:
        try:
            client.files.delete(name=uploaded.name)
        except Exception as cleanup_err:
            logger.warning("Could not delete remote file %s: %s", uploaded.name, cleanup_err)


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> List[str]:
    """Splits long transcripts into overlapping chunks without breaking words."""
    if not text:
        return []
    words = text.split()
    chunks: List[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start = max(0, end - overlap)
    return chunks
