import os
import tempfile

import streamlit as st
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

# ── Config ────────────────────────────────────────────────────
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL       = "llama3.2:1b"
COLLECTION_NAME = "pdf_chatbot"
CHUNK_SIZE      = 1000
CHUNK_OVERLAP   = 200
TOP_K           = 4
SESSION_ID      = "streamlit_session"

# ── Page setup ────────────────────────────────────────────────
st.set_page_config(page_title="PDF Chatbot", page_icon="📄", layout="wide")
st.title("📄 PDF Chatbot")

# ── Session state init ────────────────────────────────────────
for key, default in {
    "messages": [],
    "chain": None,
    "history_store": {},
    "loaded_pdf": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helpers ───────────────────────────────────────────────────
def get_session_history(session_id: str) -> ChatMessageHistory:
    if session_id not in st.session_state.history_store:
        st.session_state.history_store[session_id] = ChatMessageHistory()
    return st.session_state.history_store[session_id]


def build_chain(pdf_path: str) -> RunnableWithMessageHistory:
    """Load PDF → chunk → embed → index → build conversational RAG chain."""

    # 1. Load & split
    pages = PyPDFLoader(pdf_path).load()
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    ).split_documents(pages)

    # 2. Embed & index into Qdrant (in-memory)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        location=":memory:",
    )

    # 3. LLM + retriever
    llm = ChatOllama(model=LLM_MODEL)
    retriever = vector_store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": TOP_K, "score_threshold": 0.5},
    )

    # 4. History-aware retriever — rewrites follow-up questions
    contextualize_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the chat history and the latest user question, "
            "rewrite the question to be fully self-contained. "
            "Do NOT answer — only rewrite if needed, otherwise return as-is.",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_prompt
    )

    # 5. QA chain with retrieved context
    qa_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an assistant that answers questions strictly based on a PDF document. "
            "You MUST use only the context provided below to answer. "
            "If the context is empty or does not contain the answer, respond exactly with: "
            "'I can only answer questions about the uploaded PDF and this topic isn't covered in it.' "
            "Do NOT use any outside or general knowledge under any circumstances. "
            "Keep answers concise.\n\n{context}",
        ),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    # 6. Wrap with conversation history
    return RunnableWithMessageHistory(
        rag_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.header("Upload PDF")
    uploaded = st.file_uploader("Choose a PDF file", type="pdf")

    if uploaded:
        if uploaded.name != st.session_state.loaded_pdf:
            # Reset on new file
            st.session_state.messages = []
            st.session_state.history_store = {}
            st.session_state.chain = None
            st.session_state.loaded_pdf = uploaded.name

            with st.spinner("Processing PDF — this may take a moment…"):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded.read())
                        tmp_path = tmp.name

                    st.session_state.chain = build_chain(tmp_path)
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

            st.success(f"Ready! Chatting about **{uploaded.name}**")
        else:
            st.success(f"Loaded: **{uploaded.name}**")

    st.divider()

    if st.session_state.messages:
        if st.button("🗑 Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.history_store = {}
            st.rerun()


# ── Main chat area ────────────────────────────────────────────
if st.session_state.chain is None:
    st.info("Upload a PDF from the sidebar to get started.", icon="👈")
    st.stop()

# Render existing messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# New user input
if prompt := st.chat_input("Ask something about the PDF…"):
    # Show user message immediately
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Stream assistant response token-by-token
    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""

        try:
            for chunk in st.session_state.chain.stream(
                {"input": prompt},
                config={"configurable": {"session_id": SESSION_ID}},
            ):
                if "answer" in chunk:
                    full_response += chunk["answer"]
                    placeholder.markdown(full_response + "▌")

            placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"Error: {e}\n\nMake sure Ollama is running and both models are pulled."
            placeholder.error(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
