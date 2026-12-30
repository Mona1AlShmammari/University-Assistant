from pathlib import Path

import streamlit as st

from rag_app.config import Settings

from rag_app.ingestion import DocumentIngestor

from rag_app.vector_store import VectorStore

from rag_app.memory import ConversationMemory

from rag_app.prompt_builder import PromptBuilder

from rag_app.llm_client import LLMClient

from rag_app.schemas import RAGInput, RetrievedChunk

from rag_app.hybrid_search import HybridSearch

from rag_app.reranker import Reranker

from rag_app.query_expansion import QueryExpander

# =====================================================

# 1. PAGE CONFIGURATION

# =====================================================

st.set_page_config(

    page_title="University Assistant",

    page_icon="🎓",

    layout="wide",

    initial_sidebar_state="expanded"

)

# =====================================================

# 2. DESIGN

# =====================================================

st.markdown("""

<style>

.stApp {

    background-color: #f3f6fc;

}

section[data-testid="stSidebar"] {

    background: linear-gradient(

        180deg,

        #101b35,

        #1b3560

    );

}

section[data-testid="stSidebar"] * {

    color: #edf4ff;

}

.block-container {

    padding-top: 2rem;

    max-width: 1250px;

}

div[data-testid="stMetric"] {

    background: white;

    border: 1px solid #e5eaf4;

    padding: 18px;

    border-radius: 16px;

}

div[data-testid="stChatMessage"] {

    background: white;

    border: 1px solid #e5eaf4;

    border-radius: 16px;

}

.stButton button {

    border-radius: 10px;

    font-weight: 600;

}

h1, h2, h3 {

    color: #172a4a;

}

</style>

""", unsafe_allow_html=True)

# =====================================================

# 3. LOAD SETTINGS AND DATABASE

# =====================================================

@st.cache_resource

def load_settings():

    return Settings()

@st.cache_resource

def load_store(_settings):

    return VectorStore(_settings)

@st.cache_resource

def load_reranker(top_k):

    return Reranker(top_k=top_k)

def get_documents(settings):

    folder = Path(settings.documents_path)

    folder.mkdir(parents=True, exist_ok=True)

    supported = {".pdf", ".txt", ".md"}

    return sorted([

        path

        for path in folder.rglob("*")

        if path.is_file()

        and path.suffix.lower() in supported

    ])

def get_memory(settings):

    return ConversationMemory(settings)

def unique_sources(retrieved_chunks):

    sources = []

    seen = set()

    for item in retrieved_chunks:

        source = item.chunk.source

        page = item.chunk.page

        if page is not None:

            label = f"{source} - Page {page}"

        else:

            label = source

        if label not in seen:

            seen.add(label)

            sources.append(label)

    return sources

# =====================================================

# 4. ADVANCED RETRIEVAL

# =====================================================

def retrieve_with_advanced_steps(

    question,

    store,

    settings

):

    # STEP 1: QUERY EXPANSION

    query_expander = QueryExpander()

    expanded_queries = query_expander.expand(question)

    # STEP 2: HYBRID SEARCH

    candidate_k = max(

        settings.top_k * 4,

        settings.top_k

    )

    hybrid_search = HybridSearch(

        store=store,

        top_k=candidate_k

    )

    combined_results = {}

    for expanded_query in expanded_queries:

        query_results = hybrid_search.search(

            expanded_query

        )

        for item in query_results:

            chunk_id = item.chunk.id

            if chunk_id not in combined_results:

                combined_results[chunk_id] = {

                    "chunk": item.chunk,

                    "score": float(item.score)

                }

            else:

                combined_results[chunk_id]["score"] += float(

                    item.score

                )

    # SORT SEARCH RESULTS

    candidates = sorted(

        combined_results.values(),

        key=lambda result: result["score"],reverse=True

    )

    retrieved_candidates = [

        RetrievedChunk(

            chunk=result["chunk"],

            score=result["score"]

        )

        for result in candidates[:candidate_k]

    ]

    if not retrieved_candidates:

        return []

    # STEP 3: RERANKING

    reranker = load_reranker(settings.top_k)

    reranked_results = reranker.rerank(

        question=question,

        retrieved_chunks=retrieved_candidates

    )

    return reranked_results

# =====================================================

# 5. INITIALIZE APPLICATION

# =====================================================

try:

    settings = load_settings()

    store = load_store(settings)

    indexed_count = store.collection.count()

except Exception as exc:

    st.error("Could not initialize the application.")

    st.exception(exc)

    st.stop()

# =====================================================

# 6. SIDEBAR

# =====================================================

with st.sidebar:

    st.title(" University")

    st.subheader("Assistant")

    st.caption("YOUR ACADEMIC COMPANION")

    st.divider()

    page = st.radio(

        "NAVIGATION",

        [

            "Home",

            "Dashboard",

            "AI Assistant",

            "Documents",

            "History",

            "Settings"

        ]

    )

    st.divider()

    # ONLY INDEXED CHUNKS

    st.metric(

        "Indexed Chunks",

        indexed_count

    )

    st.divider()

    st.caption("POWERED BY RAG · CHROMADB · PYTHON")

# =====================================================

# 7. HOME PAGE

# =====================================================

if page == "Home":

    st.title(" University Assistant")

    st.caption("YOUR PERSONAL ACADEMIC AI")

    st.write("")

    # HERO SECTION

    with st.container(border=True):

        st.subheader(

            "Make your academic journey feel effortless."

        )

        st.write(

            "Your intelligent university companion."

        )

        st.write(

            "Ask questions about study plans, courses, "

            "graduation requirements and university documents."

        )

        st.write("")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.info(" Document-aware answers")

        with col2:

            st.info("Source-backed retrieval")

        with col3:

            st.info(" Built for students")

    st.write("")

    st.subheader("Everything you need to study smarter")

    st.caption(

        "One place for your academic documents, questions and answers."

    )

    # FEATURES

    features = [

        (

            "",

            "Your Documents",

            "Upload study plans, course guides and university regulations."

        ),

        (

            "",

            "Grounded AI Answers",

            "Get answers based on relevant passages from your files."

        ),

        (

            "",

            "Source-backed Retrieval",

            "See the document and page behind each answer."

        ),

        (

            "",

            "Conversation Memory",

            "Continue your questions with conversation context."

        ),

        (

            "",

            "Advanced Retrieval",

            "Combine semantic search, keyword search and reranking."

        ),

        (

            "",

            "Your Workspace",

            "Keep your documents and chat history in one place."

        )

    ]

    columns = st.columns(3)

    for index, feature in enumerate(features):

        icon, title, description = feature

        with columns[index % 3]:

            with st.container(border=True):

                st.subheader(f"{icon} {title}")

                st.caption(description)

    st.write("")

    if indexed_count > 0:

        st.success(

            f"Your knowledge base is ready: {indexed_count} indexed chunks."

        )

    else:

        st.warning("Upload your university documents and build the knowledge index."

        )

# =====================================================

# 8. DASHBOARD

# =====================================================

elif page == "Dashboard":

    st.title("Workspace Overview")

    st.caption(

        "A quick look at your academic knowledge workspace."

    )

    documents = get_documents(settings)

    memory = get_memory(settings)

    question_count = sum(

        1

        for message in memory.messages

        if message.role == "user"

    )

    # METRICS

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(

            "Documents",

            len(documents)

        )

    with col2:

        st.metric(

            "Indexed Chunks",

            indexed_count

        )

    with col3:

        st.metric(

            "Questions Asked",

            question_count

        )

    with col4:

        st.metric(

            "Memory Mode",

            settings.memory_type.title()

        )

    st.divider()

    st.subheader("Knowledge Base Status")

    if indexed_count > 0:

        st.success("Your knowledge base is ready.")

    else:

        st.warning(

            "The knowledge base is empty. Upload documents first."

        )

    st.subheader("Documents in your workspace")

    if documents:

        for document in documents:

            with st.container(border=True):

                st.write(f" **{document.name}**")

                st.caption(

                    f"{document.stat().st_size / 1024:.1f} KB"

                )

    else:

        st.info("No documents have been uploaded yet.")

# =====================================================

# 9. DOCUMENTS PAGE

# =====================================================

elif page == "Documents":

    st.title(" Document Library")

    st.caption(

        "Upload and manage your university documents."

    )

    uploaded_files = st.file_uploader(

        "Upload academic documents",

        type=["pdf", "txt", "md"],

        accept_multiple_files=True

    )

    if st.button(

        "Save Uploaded Files",

        type="primary",

        disabled=not uploaded_files

    ):

        folder = Path(settings.documents_path)

        folder.mkdir(parents=True, exist_ok=True)

        saved = 0

        for uploaded in uploaded_files:

            destination = folder / Path(uploaded.name).name

            destination.write_bytes(

                uploaded.getvalue()

            )

            saved += 1

        st.success(

            f"Saved {saved} document(s)."

        )

        st.rerun()

    st.divider()

    documents = get_documents(settings)

    st.subheader(

        f"Your Files ({len(documents)})"

    )

    if documents:

        for document in documents:

            col1, col2, col3 = st.columns([6, 1, 1])

            col1.write(f" **{document.name}**")

            col1.caption(

                f"{document.stat().st_size / 1024:.1f} KB"

            )

            col2.write(document.suffix.upper())

            if col3.button(

                "Delete",

                key=f"delete_{document}"

            ):

                document.unlink(missing_ok=True)

                st.success("Document deleted.")

                st.rerun()

    else:

        st.info("No documents yet.")

    st.divider()

    st.subheader("Knowledge Index")

    st.write(

        f"Currently indexed: **{indexed_count} chunks**"

    )

    if st.button(

        "↻ Build / Refresh Knowledge Index",

        type="primary",

        use_container_width=True

    ):

        try:

            with st.spinner(

                "Reading documents and creating searchable chunks..."

            ):

                chunks = DocumentIngestor(settings).ingest()

                store.reset()

                store.add_chunks(chunks)

            st.success(

                f"Successfully indexed {len(chunks)} chunks."

            )

            st.rerun()

        except Exception as exc:st.error("Could not build the knowledge index.")

        st.exception(exc)

# =====================================================

# 10. AI ASSISTANT PAGE

# =====================================================

elif page == "AI Assistant":

    st.title(" AI Assistant")

    st.caption(

        "Ask questions about your university documents "

        "and receive source-backed answers."

    )

    memory = get_memory(settings)

    if "chat_messages" not in st.session_state:

        st.session_state.chat_messages = [

            {

                "role": message.role,

                "content": message.content,

                "sources": []

            }

            for message in memory.messages

        ]

    if indexed_count == 0:

        st.warning(

            "Your knowledge base is empty. Open Documents, "

            "upload files and build the index first."

        )

    # DISPLAY CHAT HISTORY

    for message in st.session_state.chat_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                with st.expander("Sources Used"):

                    for source in message["sources"]:

                        st.write(f"📄 {source}")

    # CHAT INPUT

    question = st.chat_input(

        "Ask about your study plan, courses or graduation requirements..."

    )

    if question:

        st.session_state.chat_messages.append({

            "role": "user",

            "content": question,

            "sources": []

        })

        with st.chat_message("user"):

            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(

                    "Expanding your question, searching and reranking results..."

                ):

                    # QUERY EXPANSION + HYBRID SEARCH + RERANKING

                    if indexed_count == 0:

                        retrieved = []

                    else:

                        retrieved = retrieve_with_advanced_steps(

                            question=question,

                            store=store,

                            settings=settings

                        )

                    # GENERATE ANSWER

                    if not retrieved:

                        answer = (

                            "I could not find this information in the "

                            "available university documents. "

                            "Try rephrasing your question or check "

                            "that the relevant files have been indexed."

                        )

                        sources = []

                    else:

                        prompt_builder = PromptBuilder(

                            settings.system_prompt_path

                        )

                        rag_input = RAGInput(

                            system_prompt=prompt_builder.load_system_prompt(),

                            user_question=question,

                            context_memory=memory.get_context(),

                            retrieved_chunks=retrieved

                        )

                        messages = prompt_builder.build(

                            rag_input

                        )

                        answer = LLMClient(

                            settings

                        ).generate(messages)

                        sources = unique_sources(

                            retrieved

                        )

                    # SAVE CONVERSATION

                    memory.add_message(

                        "user",

                        question

                    )

                    memory.add_message(

                        "assistant",

                        answer

                    )

                # SHOW ANSWER

                st.markdown(answer)

                if sources:

                    with st.expander("Sources Used"):
                        
                     for source in sources:

                       st.write(f" {source}")

                st.session_state.chat_messages.append({

                    "role": "assistant",

                    "content": answer,

                    "sources": sources

                })

            except Exception as exc:

                st.error(

                    "Something went wrong while searching "

                    "or generating the answer."

                )

                st.exception(exc)

# =====================================================

# 11. HISTORY PAGE

# =====================================================

elif page == "History":

    st.title(" Conversation History")

    st.caption(

        "Review previous questions and answers."

    )

    memory = get_memory(settings)

    if not memory.messages:

        st.info(

            "Your conversation history will appear here "

            "after your first question."

        )

    else:

        for message in memory.messages:

            with st.chat_message(message.role):

                st.markdown(message.content)

        if st.button(

            "Clear Conversation History",

            type="secondary"

        ):

            memory.clear()

            st.session_state.chat_messages = []

            st.success("Conversation history cleared.")

            st.rerun()

# =====================================================

# 12. SETTINGS PAGE

# =====================================================

elif page == "Settings":

    st.title(" Settings")

    st.caption(

        "Review the configuration used by your RAG assistant."

    )

    left, right = st.columns(2)

    with left:

        st.subheader("Language Model")

        st.write(

            "**Provider:**",

            settings.llm_provider

        )

        st.write(

            "**Model:**",

            settings.llm_model_name

        )

        st.write(

            "**API Key:** Configured"

            if settings.llm_api_key.get_secret_value()

            else "**API Key:** Missing"

        )

        st.subheader("Retrieval")

        st.write(

            "**Embedding Model:**",

            settings.embedding_model_name

        )

        st.write(

            "**Top-K:**",

            settings.top_k

        )

    with right:

        st.subheader("Chunking")

        st.write(

            "**Chunk Size:**",

            settings.chunk_size

        )

        st.write(

            "**Chunk Overlap:**",

            settings.chunk_overlap

        )

        st.subheader("Conversation Memory")

        st.write(

            "**Mode:**",

            settings.memory_type

        )

        st.write(

            "**Window Size:**",

            settings.memory_window_size

        )

    st.divider()

    st.subheader("Retrieval Techniques")

    st.success("Query Expansion")

    st.success("Hybrid Search (Semantic + BM25)")

    st.success("Reranking (Cross-Encoder)")

    st.info(

        "To change configuration values, edit your local .env file "

        "and restart Streamlit. Keep your API key private."

    )

# =====================================================

# 13. FOOTER

# =====================================================

st.divider()

st.caption(

    "UNIVERSITY ASSISTANT · A SMARTER WAY TO STUDY"

)