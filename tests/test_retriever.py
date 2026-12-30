from unittest.mock import Mock

from rag_app.retriever import Retriever

def test_retrieve_returns_results():

    store = Mock()

    store.search.return_value = [

        {

            "id": "123",

            "text": "Software Engineering requires 155 credit hours.",

            "source": "study_plan.pdf",

            "page": 6,

            "chunk_index": 0,

            "score": 0.95

        }

    ]

    retriever = Retriever(store=store, top_k=1)

    results = retriever.retrieve(

        "How many credit hours are required?"

    )

    assert len(results) == 1

    assert results[0].chunk.source == "study_plan.pdf"

    assert results[0].chunk.page == 6

    assert results[0].score == 0.95

    store.search.assert_called_once()