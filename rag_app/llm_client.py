from openai import OpenAI

from rag_app.config import Settings

class LLMClient:

    def __init__(self, settings: Settings):

        self.settings = settings

        self.client = OpenAI(

            api_key=settings.llm_api_key.get_secret_value(),

            base_url=settings.llm_base_url

        )

    def generate(self, messages: list[dict]) -> str:

        response = self.client.chat.completions.create(

            model=self.settings.llm_model_name,

            messages=messages,

            temperature=0.3

        )

        message = response.choices[0].message

        print("\n--- LLM DEBUG ---")

        print("Finish reason:", response.choices[0].finish_reason)

        print("Content:", repr(message.content))

        print("Refusal:", message.refusal)

        print("-----------------\n")

        if not message.content:

            raise ValueError(

                "The LLM returned an empty response."

            )

        return message.content