# 🎙️ AI Meeting Summarizer & RAG Assistant

A full-stack AI Engineering application that transcribes meeting recordings, extracts strictly typed structured summaries using Pydantic, and enables semantic Q&A across past meetings via Retrieval-Augmented Generation (RAG).

---

## ✨ Key Features

- **Multi-Format Ingestion:** Upload audio/video recordings (`.mp3`, `.wav`, `.mp4`, `.m4a`) or raw text transcripts (`.txt`).
- **Native Multimodal Transcription:** Generates verbatim speaker-labeled transcripts with timestamps using the Google GenAI SDK.
- **Structured Outputs (Pydantic):** Extracts a validated JSON schema containing:
  - Meeting Title
  - Executive Summary
  - Key Decisions
  - Action Items (Task, Owner, Deadline)
  - Follow-Up Questions
- **Long-Context Handling:** Automatically applies map-reduce chunking for long transcripts (>12,000 words).
- **Persistent RAG Chat:** Indexes meeting chunks into a lightweight, pure-NumPy local vector store with cosine similarity search and source citations.
- **One-Click Exports:** Download structured meeting notes as Markdown (`.md`) or JSON (`.json`).

---

## 🛠️ Tech Stack

- **Backend:** FastAPI, Uvicorn, Pydantic
- **Frontend:** Streamlit
- **AI / LLM:** Google GenAI SDK (`gemini-3.5-flash-lite`, `gemini-embedding-001`)
- **Vector Search:** Custom Persistent NumPy Cosine Similarity Store

---

## 📁 Project Structure

```text
Meeting_summarizer/
├── backend/
│   └── main.py           # FastAPI endpoints (/process-meeting, /chat, /meetings)
├── core/
│   ├── config.py         # Environment & Gemini client configuration
│   ├── schemas.py        # Pydantic models for structured outputs & API responses
│   ├── transcriber.py    # Audio/video transcription & text chunking
│   ├── summarizer.py     # Structured summary extraction & map-reduce pipeline
│   └── rag.py            # Persistent NumPy vector store & RAG query engine
├── frontend/
│   └── app.py            # Streamlit web interface (Upload & RAG Chat tabs)
├── tests/                # Unit & API tests
├── .env.example          # Environment variable template
├── .gitignore
├── requirements.txt
└── README.md