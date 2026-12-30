import json

from pathlib import Path

from rag_app.config import Settings

from rag_app.schemas import ChatMessage, ContextMemory

class ConversationMemory:

    def __init__(self, settings: Settings):

        self.settings = settings

        self.history_path = settings.chat_history_path

        self.messages: list[ChatMessage] = []

        self.summary = ""

        self.load_history()

    def load_history(self) -> None:

        if not self.history_path.exists():

            return

        try:

            data = json.loads(

                self.history_path.read_text(encoding="utf-8")

            )

            self.messages = [

                ChatMessage(**message)

                for message in data.get("messages", [])

            ]

            self.summary = data.get("summary", "")

        except (json.JSONDecodeError, ValueError):

            self.messages = []

            self.summary = ""

    def save_history(self) -> None:

        self.history_path.parent.mkdir(

            parents=True, exist_ok=True

        )

        data = {

            "messages": [

                message.model_dump()

                for message in self.messages

            ],

            "summary": self.summary

        }

        self.history_path.write_text(

            json.dumps(data, ensure_ascii=False, indent=2),

            encoding="utf-8"

        )

    def add_message(self, role: str, content: str) -> None:

        message = ChatMessage(role=role, content=content)

        self.messages.append(message)

        if self.settings.memory_type == "window":

            self.messages = self.messages[

                -self.settings.memory_window_size * 2:

            ]

        self.save_history()

    def get_context(self) -> ContextMemory:

        return ContextMemory(

            memory_type=self.settings.memory_type,

            messages=self.messages,

            summary=self.summary

        )

    def clear(self) -> None:

        self.messages = []

        self.summary = ""

        self.save_history()