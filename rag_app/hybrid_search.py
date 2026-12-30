import re

from rank_bm25 import BM25Okapi

from rag_app.schemas import Chunk, RetrievedChunk

from rag_app.vector_store import VectorStore

class HybridSearch:

    def __init__(self, store: VectorStore, top_k: int):

        self.store = store

        self.top_k = top_k

    @staticmethod

    def tokenize(text: str) -> list[str]:

        return re.findall(r"\w+", text.lower())

    def search(self, question: str) -> list[RetrievedChunk]:

        # 1. Semantic Search

        semantic_results = self.store.search(

            question=question,

            top_k=self.top_k * 4

        )

        # 2. Get all indexed documents from ChromaDB

        data = self.store.collection.get(

            include=["documents", "metadatas"]

        )

        documents = data["documents"] or []

        metadatas = data["metadatas"] or []

        ids = data["ids"] or []

        if not documents:

            return []

        # 3. Keyword Search using BM25

        tokenized_documents = [

            self.tokenize(document)

            for document in documents

        ]

        bm25 = BM25Okapi(tokenized_documents)

        query_tokens = self.tokenize(question)

        keyword_scores = bm25.get_scores(query_tokens)

        keyword_order = sorted(

            range(len(keyword_scores)),

            key=lambda i: keyword_scores[i],

            reverse=True

        )

        # 4. Reciprocal Rank Fusion

        combined = {}

        for rank, item in enumerate(semantic_results, start=1):

            combined[item["id"]] = {

                "item": item,

                "score": 1 / (60 + rank)

            }

        for rank, index in enumerate(keyword_order, start=1):

            if keyword_scores[index] <= 0:

                continue

            chunk_id = ids[index]

            metadata = metadatas[index]

            item = {

                "id": chunk_id,

                "text": documents[index],

                "source": metadata["source"],

                "page": metadata["page"],

                "chunk_index": metadata["chunk_index"]

            }

            if chunk_id not in combined:

                combined[chunk_id] = {

                    "item": item,

                    "score": 0

                }

            combined[chunk_id]["score"] += 1 / (60 + rank)
        ranked_results = sorted(

            combined.values(),

            key=lambda x: x["score"],

            reverse=True

        )
        results = []

        for result in ranked_results[:self.top_k]:

            item = result["item"]

            results.append(

                RetrievedChunk(

                    chunk=Chunk(

                        id=item["id"],

                        text=item["text"],

                        source=item["source"],

                        page=(

                            item["page"]

                            if item["page"] != -1

                            else None

                        ),

                        chunk_index=item["chunk_index"]

                    ),

                    score=result["score"]

                )

            )

        return results