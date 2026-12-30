import argparse

from rag_app.config import Settings

from rag_app.ingestion import DocumentIngestor

from rag_app.vector_store import VectorStore

from rag_app.retriever import Retriever

from rag_app.memory import ConversationMemory

from rag_app.prompt_builder import PromptBuilder

from rag_app.llm_client import LLMClient

from rag_app.schemas import RAGInput, RAGOutput

def ingest_documents(settings):

    print("Starting document ingestion...")

    ingestor = DocumentIngestor(settings)

    chunks = ingestor.ingest()

    store = VectorStore(settings)

    store.add_chunks(chunks)

    print(f"Successfully indexed {len(chunks)} chunks.")

def chat(settings):

    store = VectorStore(settings)

    retriever = Retriever(

        store=store,

        top_k=settings.top_k

    )

    memory = ConversationMemory(settings)

    prompt_builder = PromptBuilder(

        settings.system_prompt_path

    )

    llm = LLMClient(settings)

    print("\nUniversity Assistant is ready!")

    print("Type 'exit' to stop the conversation.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() in ["exit", "quit"]:

            print("Goodbye!")

            break

        if not question:

            continue

        retrieved_chunks = retriever.retrieve(question)

        if not retrieved_chunks:

            answer = (

                "I could not find this information "

                "in the available university documents."

            )

            print(f"\nAssistant: {answer}\n")

            memory.add_message("user", question)

            memory.add_message("assistant", answer)

            continue

        rag_input = RAGInput(

            system_prompt=prompt_builder.load_system_prompt(),

            user_question=question,

            context_memory=memory.get_context(),

            retrieved_chunks=retrieved_chunks

        )

        messages = prompt_builder.build(rag_input)

        answer = llm.generate(messages)

        sources = list(dict.fromkeys(

            f"{item.chunk.source}"

            + (

                f" (Page {item.chunk.page})"

                if item.chunk.page is not None

                else ""

            )

            for item in retrieved_chunks

        ))

        result = RAGOutput(

            answer=answer,

            sources=sources

        )

        print(f"\nAssistant: {result.answer}")

        print("\nSources:")

        for source in result.sources:

            print(f"- {source}")

        print()

        memory.add_message("user", question)

        memory.add_message("assistant", answer)

def reset_database(settings):

    store = VectorStore(settings)

    store.reset()

    print("Vector database has been reset.")

def main():

    parser = argparse.ArgumentParser(

        description="University Assistant RAG System"

    )

    parser.add_argument(

        "command",

        choices=["ingest", "chat", "reset"],

        help="Choose ingest, chat, or reset"

    )

    args = parser.parse_args()

    settings = Settings()

    if args.command == "ingest":

        ingest_documents(settings)

    elif args.command == "chat":

        chat(settings)

    elif args.command == "reset":

        reset_database(settings)

if __name__ == "__main__":

    main()