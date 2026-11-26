import logging
import shutil
import uuid
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from core.config import settings
from core.rag import MeetingRAG
from core.schemas import ChatRequest, ChatResponse, ProcessResponse
from core.summarizer import generate_structured_summary
from core.transcriber import transcribe_file

logger = logging.getLogger(__name__)

app = FastAPI(title="Meeting Summarizer API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag_engine = MeetingRAG()


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "model": settings.GEMINI_MODEL}


@app.get("/meetings")
def list_meetings() -> dict:
    return {"meetings": rag_engine.list_meetings()}


@app.post("/process-meeting", response_model=ProcessResponse)
async def process_meeting(file: UploadFile = File(...)) -> ProcessResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp3", ".wav", ".mp4", ".m4a", ".txt"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload .mp3, .wav, .mp4, .m4a, or .txt",
        )

    meeting_id = uuid.uuid4().hex[:10]
    temp_path = settings.TEMP_DIR / f"{meeting_id}_{file.filename}"

    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info("Processing meeting %s (%s)", meeting_id, file.filename)
        transcript = transcribe_file(temp_path)
        if not transcript.strip():
            raise HTTPException(status_code=422, detail="Transcript is empty.")

        summary = generate_structured_summary(transcript)
        rag_engine.index_meeting(meeting_id, summary.meeting_title, transcript)

        return ProcessResponse(
            meeting_id=meeting_id,
            transcript=transcript,
            summary=summary,
            markdown_export=summary.to_markdown(),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to process meeting: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.post("/chat", response_model=ChatResponse)
def chat_with_meetings(request: ChatRequest) -> ChatResponse:
    try:
        answer, sources = rag_engine.query(
            question=request.question,
            meeting_id=request.meeting_id,
            top_k=request.top_k,
        )
        return ChatResponse(answer=answer, sources=sources)
    except Exception as exc:
        logger.exception("RAG query failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc