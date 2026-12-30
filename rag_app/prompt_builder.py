from pathlib import Path

from rag_app.schemas import RAGInput

class PromptBuilder:

    def __init__(self, system_prompt_path: Path):

        self.system_prompt_path = system_prompt_path

    def load_system_prompt(self) -> str:

        return self.system_prompt_path.read_text(

            encoding="utf-8"

        )

    def build(self, rag_input: RAGInput) -> list[dict]:

        system_prompt = self.load_system_prompt()

        memory_text = "\n".join(

            f"{message.role}: {message.content}"

            for message in rag_input.context_memory.messages

        )

        retrieved_text = "\n\n".join(

            (

                f"Source: {item.chunk.source}\n"

                f"Page: {item.chunk.page}\n"

                f"Content: {item.chunk.text[:800]}"

            )

            for item in rag_input.retrieved_chunks[:2]

        )

        user_prompt = f"""

Conversation History:

{memory_text}

Retrieved University Documents:

{retrieved_text}

Student Question:

{rag_input.user_question}

Answer using only the retrieved university documents.

Mention the source and page when available.

"""

        return [

            {

                "role": "system",

                "content": system_prompt

            },

            {

                "role": "user",

                "content": user_prompt

            }

        ]