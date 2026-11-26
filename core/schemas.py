from typing import List, Optional
from pydantic import BaseModel, Field


class ActionItem(BaseModel):
    task: str = Field(description="Concrete, actionable task to be completed.")
    owner: str = Field(default="Unassigned", description="Person or team responsible.")
    deadline: str = Field(default="TBD", description="Due date or timeframe if mentioned.")


class MeetingSummary(BaseModel):
    meeting_title: str = Field(description="Short, descriptive title for the meeting.")
    executive_summary: List[str] = Field(
        description="3 to 5 concise bullet points summarizing the core discussion."
    )
    key_decisions: List[str] = Field(
        description="List of concrete decisions finalized during the meeting."
    )
    action_items: List[ActionItem] = Field(
        description="Actionable tasks with assigned owners and deadlines."
    )
    follow_up_questions: List[str] = Field(
        description="Unresolved topics or open questions requiring future discussion."
    )

    def to_markdown(self) -> str:
        lines = [f"# {self.meeting_title}", "", "## Executive Summary"]
        lines.extend([f"- {item}" for item in self.executive_summary])

        lines.extend(["", "## Key Decisions"])
        if self.key_decisions:
            lines.extend([f"- {d}" for d in self.key_decisions])
        else:
            lines.append("- None recorded.")

        lines.extend(["", "## Action Items"])
        if self.action_items:
            lines.append("| Task | Owner | Deadline |")
            lines.append("| --- | --- | --- |")
            for a in self.action_items:
                lines.append(f"| {a.task} | {a.owner} | {a.deadline} |")
        else:
            lines.append("- None recorded.")

        lines.extend(["", "## Follow-Up Questions & Unresolved Topics"])
        if self.follow_up_questions:
            lines.extend([f"- {q}" for q in self.follow_up_questions])
        else:
            lines.append("- None recorded.")

        return "\n".join(lines)


class ProcessResponse(BaseModel):
    meeting_id: str
    transcript: str
    summary: MeetingSummary
    markdown_export: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=2)
    meeting_id: Optional[str] = Field(
        default=None, description="Optional meeting ID to restrict search."
    )
    top_k: int = Field(default=5, ge=1, le=15)


class ChatResponse(BaseModel):
    answer: str
    sources: List[str]