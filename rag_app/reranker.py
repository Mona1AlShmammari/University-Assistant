from sentence_transformers import CrossEncoder

from rag_app.schemas import Chunk, RetrievedChunk

class Reranker:

    def __init__(

        self,

        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",

        top_k: int = 2

    ):

        self.model = CrossEncoder(model_name)

        self.top_k = top_k

    def rerank(

        self,

        question: str,

        retrieved_chunks: list[RetrievedChunk]

    ) -> list[RetrievedChunk]:

        if not retrieved_chunks:

            return []

        # Prepare question and document pairs

        pairs = [

            (question, item.chunk.text)

            for item in retrieved_chunks

        ]

        # Calculate relevance scores

        scores = self.model.predict(pairs)

        # Sort documents by relevance score

        ranked_results = sorted(

            zip(retrieved_chunks, scores),

            key=lambda result: float(result[1]),

            reverse=True

        )

        results = []

        for item, score in ranked_results[:self.top_k]:

            # Convert the original chunk into a dictionary

            chunk_data = item.chunk.model_dump()

            # Validate the chunk using the current schema

            new_chunk = Chunk.model_validate(chunk_data)

            # Build the reranked result

            new_result = RetrievedChunk.model_validate({

                "chunk": new_chunk.model_dump(),

                "score": float(score)

            })

            results.append(new_result)

        return results