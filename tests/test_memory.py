from rag_app.memory import ConversationMemory

from rag_app.config import Settings

def test_add_message():

    settings = Settings()

    memory = ConversationMemory(settings)

    memory.clear()

    memory.add_message("user", "Hello")

    context = memory.get_context()

    assert len(context.messages) == 1

    assert context.messages[0].content == "Hello"

    memory.clear()

def test_memory_window_limit():

    settings = Settings()

    memory = ConversationMemory(settings)

    memory.clear()

    for i in range(8):

        memory.add_message("user", f"Question {i}")

        memory.add_message("assistant", f"Answer {i}")

    context = memory.get_context()

    assert len(context.messages) <= settings.memory_window_size * 2

    memory.clear()