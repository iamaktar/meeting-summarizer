import json
import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(page_title="AI Meeting Summarizer", page_icon="🎙️", layout="wide")
st.title("🎙️ AI Meeting Summarizer & RAG Assistant")
st.caption("Upload audio, video, or transcripts to extract structured notes and chat with past meetings.")

tab_upload, tab_chat = st.tabs(["📤 Upload & Summarize", "💬 Chat with Meetings (RAG)"])

with tab_upload:
    uploaded_file = st.file_uploader(
        "Upload a meeting recording or transcript",
        type=["mp3", "wav", "mp4", "m4a", "txt"],
    )

    if uploaded_file and st.button("Process Meeting", type="primary"):
        with st.spinner("Transcribing, summarizing, and indexing into vector DB..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            try:
                resp = requests.post(f"{API_BASE_URL}/process-meeting", files=files, timeout=600)
                if not resp.ok:
                    st.error(f"Backend error ({resp.status_code}): {resp.text}")
                else:
                    st.session_state["last_result"] = resp.json()
                    st.success("Meeting processed and indexed!")
            except requests.RequestException as err:
                st.error(f"Connection error: {err}")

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
    meetings = []
    try:
        m_resp = requests.get(f"{API_BASE_URL}/meetings", timeout=10)
        if m_resp.ok:
            meetings = m_resp.json().get("meetings", [])
    except requests.RequestException:
        st.warning("Backend API is unreachable. Make sure FastAPI is running.")

    options = {"All Indexed Meetings": None}
    for m in meetings:
        options[f"{m['title']} ({m['meeting_id']})"] = m["meeting_id"]

    selected_label = st.selectbox("Scope", list(options.keys()))
    selected_meeting_id = options[selected_label]

    question = st.text_input("Ask a question (e.g., 'What did we decide about the Q3 budget?')")
    if st.button("Ask AI") and question.strip():
        with st.spinner("Searching vector database and generating answer..."):
            try:
                payload = {"question": question, "meeting_id": selected_meeting_id, "top_k": 5}
                c_resp = requests.post(f"{API_BASE_URL}/chat", json=payload, timeout=60)
                if not c_resp.ok:
                    st.error(f"Backend error ({c_resp.status_code}): {c_resp.text}")
                else:
                    data = c_resp.json()
                    st.markdown("### Answer")
                    st.write(data["answer"])
                    if data["sources"]:
                        st.markdown("**Sources:**")
                        for s in data["sources"]:
                            st.markdown(f"- `{s}`")
            except requests.RequestException as err:
                st.error(f"Chat request failed: {err}")
