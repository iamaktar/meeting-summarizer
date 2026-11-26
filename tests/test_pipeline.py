from core.schemas import ActionItem, MeetingSummary
from core.transcriber import chunk_text


def test_chunk_text_overlap():
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = chunk_text(text, chunk_size=40, overlap=10)
    assert len(chunks) == 3
    assert "word30" in chunks[0] and "word30" in chunks[1]


def test_meeting_summary_markdown_export():
    summary = MeetingSummary(
        meeting_title="Q3 Product Sync",
        executive_summary=["Reviewed Q3 roadmap.", "Approved budget increase."],
        key_decisions=["Launch v2.0 on October 15."],
        action_items=[ActionItem(task="Finalize API docs", owner="Alex", deadline="Friday")],
        follow_up_questions=["Who owns load testing?"],
    )
    md = summary.to_markdown()
    assert "# Q3 Product Sync" in md
    assert "| Finalize API docs | Alex | Friday |" in md
    assert "Launch v2.0 on October 15." in md