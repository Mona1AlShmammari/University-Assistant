from rag_app.schemas import Chunk, RetrievedChunk

from rag_app.vector_store import VectorStore

class Retriever:

    def __init__(self, store: VectorStore, top_k: int):

        self.store = store

        self.top_k = top_k

    def retrieve(self, question: str) -> list[RetrievedChunk]:

        results = self.store.search(

            question=question,

            top_k=self.top_k

        )

        return [

            RetrievedChunk(

                chunk=Chunk(

                    id=item["id"],

                    text=item["text"],

                    source=item["source"],

                    page=item["page"],

                    chunk_index=item["chunk_index"]

                ),

                score=item["score"]

            )

            for item in results

        ]