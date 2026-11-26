import json
import sys
import uuid
from pathlib import Path
import streamlit as st

# Ensure the project root is on Python's path so `core` imports work on Streamlit Cloud
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.config import settings
from core.rag import MeetingRAG
from core.schemas import MeetingSummary
from core.summarizer import generate_structured_summary
from core.transcriber import transcribe_file

st.set_page_config(page_title="AI Meeting Summarizer", page_icon="🎙️", layout="wide")
st.title("🎙️ AI Meeting Summarizer & RAG Assistant")
st.caption("Upload audio, video, or transcripts to extract structured notes and chat with past meetings.")


@st.cache_resource
def get_rag() -> MeetingRAG:
    return MeetingRAG()


def format_markdown(summary: MeetingSummary) -> str:
    lines = [
        f"# {summary.meeting_title}",
        "",
        "## Executive Summary",
        *[f"- {item}" for item in summary.executive_summary],
        "",
        "## Key Decisions",
        *([f"- {d}" for d in summary.key_decisions] or ["- None recorded."]),
        "",
        "## Action Items",
    ]
    if summary.action_items:
        for item in summary.action_items:
            lines.append(f"- **{item.task}** — Owner: {item.owner} | Deadline: {item.deadline}")
    else:
        lines.append("- None recorded.")

    lines.extend([
        "",
        "## Follow-Up Questions",
        *([f"- {q}" for q in summary.follow_up_questions] or ["- None recorded."]),
    ])
    return "\n".join(lines)


rag = get_rag()

tab_upload, tab_chat = st.tabs(["📤 Upload & Summarize", "💬 Chat with Meetings (RAG)"])

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload a meeting recording or transcript",
        type=["mp3", "wav", "mp4", "m4a", "txt"],
    )

    if uploaded_file and st.button("Process Meeting", type="primary"):
        with st.spinner("Transcribing, summarizing, and indexing into vector DB..."):
            meeting_id = uuid.uuid4().hex[:10]
            temp_path = settings.TEMP_DIR / f"{meeting_id}_{uploaded_file.name}"
            try:
                temp_path.write_bytes(uploaded_file.getvalue())
                transcript = transcribe_file(temp_path)
                if not transcript:
                    st.error("Transcript is empty. Please upload a valid file.")
                else:
                    summary = generate_structured_summary(transcript)
                    rag.index_meeting(
                        meeting_id=meeting_id,
                        title=summary.meeting_title,
                        transcript=transcript,
                    )
                    st.session_state["last_result"] = {
                        "meeting_id": meeting_id,
                        "summary": summary.model_dump(),
                        "transcript": transcript,
                        "markdown_export": format_markdown(summary),
                    }
                    st.success("Meeting processed and indexed!")
            except Exception as err:
                st.error(f"Error processing meeting: {err}")
            finally:
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)

    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        summary = result["summary"]

        st.subheader(summary["meeting_title"])
        st.caption(f"Meeting ID: `{result['meeting_id']}`")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Executive Summary")
            for bullet in summary["executive_summary"]:
                st.markdown(f"- {bullet}")

            st.markdown("### Key Decisions")
            for decision in summary["key_decisions"] or ["None recorded."]:
                st.markdown(f"- {decision}")

        with col2:
            st.markdown("### Action Items")
            if summary["action_items"]:
                st.table(summary["action_items"])
            else:
                st.info("No action items detected.")

            st.markdown("### Follow-Up Questions")
            for q in summary["follow_up_questions"] or ["None recorded."]:
                st.markdown(f"- {q}")

        st.divider()
        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "⬇️ Download Markdown (.md)",
                data=result["markdown_export"],
                file_name=f"{result['meeting_id']}_summary.md",
                mime="text/markdown",
            )
        with dl2:
            st.download_button(
                "⬇️ Download JSON (.json)",
                data=json.dumps(summary, indent=2),
                file_name=f"{result['meeting_id']}_summary.json",
                mime="application/json",
            )

        with st.expander("View Full Transcript"):
            st.text(result["transcript"])

with tab_chat:
    st.subheader("Ask Questions Across Your Meetings")
    meetings = rag.list_meetings()

    options = {"All Indexed Meetings": None}
    for m in meetings:
        options[f"{m['title']} ({m['meeting_id']})"] = m["meeting_id"]

    selected_label = st.selectbox("Scope", list(options.keys()))
    selected_meeting_id = options[selected_label]

    question = st.text_input("Ask a question (e.g., 'What did we decide about the Q3 budget?')")
    if st.button("Ask AI") and question.strip():
        with st.spinner("Searching vector database and generating answer..."):
            try:
                answer, sources = rag.query(
                    question=question,
                    meeting_id=selected_meeting_id,
                    top_k=5,
                )
                st.markdown("### Answer")
                st.write(answer)
                if sources:
                    st.markdown("**Sources:**")
                    for s in sources:
                        st.markdown(f"- `{s}`")
            except Exception as err:
                st.error(f"Chat request failed: {err}")