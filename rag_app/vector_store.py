from pathlib import Path

import chromadb

from sentence_transformers import SentenceTransformer

from rag_app.config import Settings

from rag_app.schemas import Chunk

class VectorStore:

    def __init__(self, settings: Settings):

        self.settings = settings

        # Load the embedding model

        self.embedding_model = SentenceTransformer(

            settings.embedding_model_name

        )

        # Create persistent ChromaDB client

        self.client = chromadb.PersistentClient(

            path=str(settings.vector_db_path)

        )

        # Create or get collection

        self.collection = self.client.get_or_create_collection(

            name=settings.collection_name,

            metadata={"hnsw:space": "cosine"}

        )

    def add_chunks(self, chunks: list[Chunk]) -> None:

        if not chunks:

            return

        embeddings = self.embedding_model.encode(

            [chunk.text for chunk in chunks]

        ).tolist()

        self.collection.upsert(

            ids=[chunk.id for chunk in chunks],

            documents=[chunk.text for chunk in chunks],

            embeddings=embeddings,

            metadatas=[

                {

                    "source": chunk.source,

                    "page": chunk.page if chunk.page is not None else -1,

                    "chunk_index": chunk.chunk_index

                }

                for chunk in chunks

            ]

        )

    def search(self, question: str, top_k: int) -> list[dict]:

        query_embedding = self.embedding_model.encode(

            question

        ).tolist()

        results = self.collection.query(

            query_embeddings=[query_embedding],

            n_results=top_k

        )

        items = []

        if not results["ids"] or not results["ids"][0]:

            return items

        for i in range(len(results["ids"][0])):

            metadata = results["metadatas"][0][i]

            distance = results["distances"][0][i]

            items.append({

                "id": results["ids"][0][i],

                "text": results["documents"][0][i],

                "source": metadata["source"],

                "page": metadata["page"] if metadata["page"] != -1 else None,

                "chunk_index": metadata["chunk_index"],

                "score": 1.0 - distance

            })

        return items

    def reset(self) -> None:

        self.client.delete_collection(

            name=self.settings.collection_name

        )

        self.collection = self.client.get_or_create_collection(

            name=self.settings.collection_name,

            metadata={"hnsw:space": "cosine"}

        )