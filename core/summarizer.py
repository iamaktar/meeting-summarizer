import logging
from google import genai
from google.genai import types
from core.config import get_genai_client, settings
from core.schemas import MeetingSummary
from core.transcriber import chunk_text

logger = logging.getLogger(__name__)


def _summarize_chunk(client: genai.Client, chunk: str, index: int) -> str:
    prompt = (
        f"You are an expert meeting analyst. Summarize section {index + 1} of a long meeting "
        "transcript. Preserve all speaker names, decisions, tasks, owners, deadlines, and open questions.\n\n"
        f"TRANSCRIPT SECTION:\n{chunk}"
    )
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=prompt,
    )
    return response.text or ""


def _clean_json_text(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def generate_structured_summary(transcript: str) -> MeetingSummary:
    """Generates a strictly typed MeetingSummary using Gemini Structured Outputs."""
    client = get_genai_client()

    word_count = len(transcript.split())
    working_text = transcript
    if word_count > 12000:
        logger.info("Long transcript (%d words). Running map-reduce chunking.", word_count)
        chunks = chunk_text(transcript, chunk_size=4000, overlap=250)
        condensed = [_summarize_chunk(client, c, i) for i, c in enumerate(chunks)]
        working_text = "\n\n---\n\n".join(condensed)

    system_instruction = (
        "You are a Senior Executive Assistant and AI Meeting Analyst. "
        "Extract accurate, concise, structured meeting notes from the transcript. "
        "Infer speaker roles/names when present. Never hallucinate deadlines or owners."
    )

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=f"Analyze this meeting transcript and produce the structured summary:\n\n{working_text}",
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=MeetingSummary,
            temperature=0.2,
        ),
    )

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, MeetingSummary):
        return parsed
    if isinstance(parsed, dict):
        return MeetingSummary.model_validate(parsed)

    raw_text = response.text or ""
    if not raw_text.strip():
        raise RuntimeError("Gemini returned an empty response for meeting summary.")
    return MeetingSummary.model_validate_json(_clean_json_text(raw_text))
