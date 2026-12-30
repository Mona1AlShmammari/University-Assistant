from typing import Literal

from pydantic import BaseModel, Field

class Chunk(BaseModel):

    id: str

    text: str

    source: str

    page: int | None = None

    chunk_index: int

class RetrievedChunk(BaseModel):

    chunk: Chunk

    score: float

class ChatMessage(BaseModel):

    role: Literal["user", "assistant"]

    content: str

class ContextMemory(BaseModel):

    memory_type: Literal["window", "buffer", "summary"]

    messages: list[ChatMessage] = Field(default_factory=list)

    summary: str = ""

class RAGInput(BaseModel):

    system_prompt: str

    user_question: str

    context_memory: ContextMemory

    retrieved_chunks: list[RetrievedChunk]

class RAGOutput(BaseModel):

    answer: str

    sources: list[str] = Field(default_factory=list)