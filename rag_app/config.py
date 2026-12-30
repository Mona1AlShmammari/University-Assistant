from pathlib import Path

from typing import Literal

from pydantic import Field, SecretStr, model_validator

from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):

    model_config = SettingsConfigDict(

        env_file=".env",

        env_file_encoding="utf-8",

        extra="ignore"

    )

    rag_type: Literal["naive"] = "naive"
    creativity_level: Literal["advanced"] = "advanced"
    llm_provider: Literal["groq", "openai", "anthropic"] = "groq"
    llm_model_name: str
    llm_api_key: SecretStr
    llm_base_url: str = ""
    embedding_model_name: str
    chunk_size: int = Field(gt=0)
    chunk_overlap: int = Field(ge=0)
    top_k: int = Field(gt=0)

    memory_type: Literal["window", "buffer", "summary"] = "window"
    memory_window_size: int = Field(gt=0)

    vector_db_path: Path

    collection_name: str

    documents_path: Path

    chunks_output_path: Path

    system_prompt_path: Path

    chat_history_path: Path

    @model_validator(mode="after")

    def validate_chunk_settings(self):

        if self.chunk_overlap >= self.chunk_size:

            raise ValueError(

                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE"

            )

        return self
