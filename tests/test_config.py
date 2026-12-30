import pytest

from pydantic import ValidationError

from rag_app.config import Settings

def test_settings_load_successfully():

    settings = Settings()

    assert settings.llm_provider == "groq"

    assert settings.chunk_size == 800

    assert settings.chunk_overlap == 150

def test_settings_reject_invalid_overlap():

    with pytest.raises(ValidationError):

        Settings(

            chunk_size=800,

            chunk_overlap=800

        )