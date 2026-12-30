import json

import hashlib

from pathlib import Path

from pypdf import PdfReader

from rag_app.config import Settings

from rag_app.schemas import Chunk

class DocumentIngestor:

    def __init__(self, settings: Settings):

        self.settings = settings

    def load_documents(self) -> list[Chunk]:

        documents_path = self.settings.documents_path

        all_chunks = []

        supported_extensions = {".pdf", ".txt", ".md"}

        for file_path in documents_path.rglob("*"):

            if not file_path.is_file():

                continue

            if file_path.suffix.lower() not in supported_extensions:

                continue

            source = str(file_path.relative_to(documents_path))

            if file_path.suffix.lower() == ".pdf":

                reader = PdfReader(str(file_path))

                for page_number, page in enumerate(reader.pages, start=1):

                    text = page.extract_text() or ""

                    chunks = self.split_text(

                        text,

                        source,

                        page_number

                    )

                    all_chunks.extend(chunks)

            else:

                text = file_path.read_text(encoding="utf-8")

                chunks = self.split_text(

                    text,

                    source,

                    None

                )

                all_chunks.extend(chunks)

        return all_chunks

    def split_text(

        self,

        text: str,

        source: str,

        page: int | None

    ) -> list[Chunk]:

        chunk_size = self.settings.chunk_size

        overlap = self.settings.chunk_overlap

        text = " ".join(text.split())

        chunks = []

        start = 0

        chunk_index = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunk_id = hashlib.sha256(

                    f"{source}:{page}:{chunk_index}:{chunk_text}".encode("utf-8")

                ).hexdigest()

                chunks.append(

                    Chunk(

                        id=chunk_id,

                        text=chunk_text,

                        source=source,

                        page=page,

                        chunk_index=chunk_index

                    )

                )

            if end == len(text):

                break

            start = end - overlap

            chunk_index += 1

        return chunks

    def save_chunks(self, chunks: list[Chunk]) -> None:

        output_path = self.settings.chunks_output_path

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:

            for chunk in chunks:

                file.write(chunk.model_dump_json() + "\n")

    def ingest(self) -> list[Chunk]:

        chunks = self.load_documents()

        self.save_chunks(chunks)

        print(f"Successfully processed {len(chunks)} chunks.")

        return chunks