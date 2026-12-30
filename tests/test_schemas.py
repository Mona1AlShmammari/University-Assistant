import pytest

from pydantic import ValidationError

from rag_app.schemas import (

    Chunk,

    ChatMessage,

    ContextMemory,

    RAGInput,

    RAGOutput

)

def test_chunk_creation():

    chunk = Chunk(

        id="123",

        text="University information",

        source="study_plan.pdf",

        page=6,

        chunk_index=0

    )

    assert chunk.source == "study_plan.pdf"

    assert chunk.page == 6

def test_chunk_requires_text():

    with pytest.raises(ValidationError):

        Chunk(

            id="123",

            source="study_plan.pdf",

            chunk_index=0

        )

def test_chat_message():

    message = ChatMessage(

        role="user",

        content="Hello"

    )

    assert message.role == "user"

def test_context_memory():

    memory = ContextMemory(

        memory_type="window"

    )

    assert memory.messages == []

def test_rag_output():

    output = RAGOutput(

        answer="155 credit hours",

        sources=["study_plan.pdf"]

    )

    assert output.answer == "155 credit hours"

    assert len(output.sources) == 1

def test_invalid_message_role():

    with pytest.raises(ValidationError):

        ChatMessage(

            role="system",

            content="Hello"

        )