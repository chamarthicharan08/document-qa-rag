"""
main.py
Streamlit front-end for the Document Q&A RAG app.

Run with:
    streamlit run app/main.py
"""

import os
import sys
import tempfile

import streamlit as st

# Allow importing the rag package from the project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from rag.ingest import load_and_chunk_documents
from rag.vectorstore import VectorStore
from rag.query import answer_question

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📄", layout="wide")

st.title("📄 Document Q&A — RAG Chatbot")
st.caption(
    "Upload PDFs or text files, then ask questions. Answers are grounded "
    "only in what you upload — no hallucinated facts from outside the docs."
)

# --- Session state setup ---
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- Sidebar: upload + index documents ---
with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "PDF, TXT, or MD files", type=["pdf", "txt", "md"], accept_multiple_files=True
    )

    if st.button("Build knowledge base", type="primary", disabled=not uploaded_files):
        with tempfile.TemporaryDirectory() as tmp_dir:
            for f in uploaded_files:
                path = os.path.join(tmp_dir, f.name)
                with open(path, "wb") as out:
                    out.write(f.read())

            with st.spinner("Chunking documents..."):
                chunks = load_and_chunk_documents(tmp_dir)

            if not chunks:
                st.error("Couldn't extract any text from the uploaded files.")
            else:
                with st.spinner(f"Embedding {len(chunks)} chunks locally..."):
                    vs = VectorStore()
                    vs.build(chunks)
                    st.session_state.vectorstore = vs
                st.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} file(s).")

    if not os.environ.get("GROQ_API_KEY"):
        st.warning("Set the GROQ_API_KEY environment variable to enable answers.")

    st.divider()
    st.caption("This app runs embeddings locally (sentence-transformers + FAISS) "
               "and only calls an LLM API for the final answer generation step.")

# --- Main area: chat interface ---
st.header("2. Ask a question")

if st.session_state.vectorstore is None:
    st.info("Upload and index documents in the sidebar to get started.")
else:
    question = st.text_input("Your question", placeholder="e.g. What does this document say about...")

    if st.button("Ask") and question:
        with st.spinner("Retrieving relevant context and generating answer..."):
            result = answer_question(question, st.session_state.vectorstore)
        st.session_state.chat_history.append((question, result))

    for q, result in reversed(st.session_state.chat_history):
        st.markdown(f"**Q: {q}**")
        st.write(result["answer"])
        if result.get("sources"):
            st.caption(f"Sources: {', '.join(result['sources'])}")
        st.divider()
