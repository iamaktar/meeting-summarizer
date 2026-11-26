# 🎙️ AI Meeting Summarizer & RAG Assistant

An end-to-end AI application that transcribes meeting recordings, extracts strictly typed structured summaries with Pydantic, and lets you chat across past meetings using Retrieval-Augmented Generation (RAG).

**Live Demo:** [ai-meetingsummarizer.streamlit.app](https://ai-meetingsummarizer.streamlit.app/)

![AI Meeting Summarizer Demo](assets/demo.png)

---

## ✨ Key Features

- **Multi-Format Uploads:** Supports audio/video files (`.mp3`, `.wav`, `.mp4`, `.m4a`) and text transcripts (`.txt`).
- **Multimodal Transcription:** Produces speaker-labeled transcripts with timestamps via the Google GenAI SDK.
- **Structured Summaries (Pydantic):** Extracts validated JSON outputs with:
  - Meeting Title
  - Executive Summary
  - Key Decisions
  - Action Items (Task, Owner, Deadline)
  - Follow-Up Questions
- **Long-Transcript Support:** Uses map-reduce chunking automatically for meetings over 12,000 words.
- **RAG Q&A with Citations:** Indexes meeting chunks into a persistent NumPy cosine-similarity vector store for semantic search across one or all meetings.
- **Export Ready:** Download summaries as Markdown (`.md`) or JSON (`.json`) in one click.

---

## 🛠️ Tech Stack

- **Frontend:** Streamlit
- **Backend API:** FastAPI, Uvicorn, Pydantic
- **AI / LLM:** Google GenAI SDK (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Vector Search:** Custom Persistent NumPy Cosine Similarity Store
- **Containerization:** Docker & Docker Compose

---

## 📁 Project Structure

```text
Meeting_summarizer/
├── assets/
│   └── demo.png           # Application UI screenshot
├── backend/
│   └── main.py            # FastAPI REST endpoints (/process-meeting, /chat, /meetings)
├── core/
│   ├── config.py          # Environment & Gemini client configuration
│   ├── schemas.py         # Pydantic models for structured outputs & API responses
│   ├── transcriber.py     # Audio/video transcription & text chunking
│   ├── summarizer.py      # Structured summary extraction & map-reduce pipeline
│   └── rag.py             # Persistent NumPy vector store & RAG query engine
├── frontend/
│   └── app.py             # Streamlit web app (Upload & RAG Chat tabs)
├── tests/                 # Unit & API tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── sample_meeting.txt     # Sample transcript for quick testing
└── README.md