from pathlib import Path

from rag_app.ingestion import DocumentIngestor

from rag_app.config import Settings

def test_split_text_into_chunks():

    settings = Settings()

    ingestor = DocumentIngestor(settings)

    text = "University information. " * 100

    chunks = ingestor.split_text(

        text=text,

        source="test.txt",

        page=None

    )

    assert len(chunks) > 1

    for chunk in chunks:

        assert chunk.text

        assert chunk.source == "test.txt"

        assert chunk.page is None

def test_chunk_ids_are_unique():

    settings = Settings()

    ingestor = DocumentIngestor(settings)

    text = "University information. " * 100

    chunks = ingestor.split_text(

        text=text,

        source="test.txt",

        page=None

    )

    ids = [chunk.id for chunk in chunks]

    assert len(ids) == len(set(ids))