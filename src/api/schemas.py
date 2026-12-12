from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="User question"
    )
    # Optional and backward compatible: clients that send only
    # "question" continue to work exactly as before.
    chat_history: list[ChatMessage] = Field(
        default_factory=list,
        description="Previous conversation messages, oldest first"
    )


class SourceResponse(BaseModel):
    section: str
    source_url: str


class AnswerResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[SourceResponse]