# 📄 Document Q&A — RAG Chatbot

A Retrieval-Augmented Generation (RAG) app that lets you upload your own
documents (PDF, TXT, MD) and ask questions about them in plain English.
Answers are grounded in your documents — the app retrieves the most relevant
passages first, then asks an LLM to answer using only that context, and
shows you which source file each answer came from.

**Live demo:** _add your deployed link here once hosted_

## Why this project

Most "I trained a model" projects stop at a notebook. This one is a full
pipeline someone can actually run and interact with:

- **Retrieval**: local embeddings (no external API needed for this step)
- **Vector search**: FAISS similarity search over your documents
- **Generation**: an LLM answers using retrieved context, with source
  attribution so answers aren't hallucinated

## Architecture
            ┌─────────────────┐
Upload PDF/  │                 │
TXT files ──▶│  rag/ingest.py  │  extracts + chunks text
│                 │
└────────┬────────┘
│
▼
┌─────────────────┐
│ rag/vectorstore │  embeds chunks locally
│      .py        │  (sentence-transformers)
│                 │  + builds FAISS index
└────────┬────────┘
│
User question ────┼────────▶ similarity search (top-k chunks)
│
▼
┌─────────────────┐
│  rag/query.py   │  builds prompt with retrieved
│                 │  context, calls Groq API
└────────┬────────┘
│
▼
┌─────────────────┐
│  app/main.py    │  Streamlit UI: upload, ask,
│   (Streamlit)   │  view answer + sources
└─────────────────┘
## Tech stack

| Layer | Tool |
|---|---|
| UI | Streamlit |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, runs locally) |
| Vector search | FAISS |
| PDF parsing | pypdf |
| Answer generation | Groq API (free tier, Llama 3.3 70B) |

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/document-qa-rag.git
cd document-qa-rag

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
cp .env.example .env
# edit .env and paste your Groq API key (free at console.groq.com/keys)

# 5. Run the app
streamlit run app/main.py
```

The first run downloads the local embedding model (~80MB) — after that,
everything except the final answer step runs offline.

## Usage

1. Upload one or more PDF/TXT/MD files in the sidebar (there's a sample file
   in `sample_docs/` you can use to try it immediately)
2. Click **Build knowledge base**
3. Ask a question in plain English
4. The app shows the answer plus which source file(s) it used

## Project structure
document-qa-rag/
├── app/
│   └── main.py          # Streamlit UI
├── rag/
│   ├── ingest.py         # PDF/TXT loading + chunking
│   ├── vectorstore.py    # Embeddings + FAISS index
│   └── query.py          # Retrieval + prompt + LLM call
├── sample_docs/
│   └── company_handbook.txt
├── requirements.txt
├── .env.example
└── README.md
## Possible improvements

- Swap FAISS for a persistent vector DB (Chroma, Pinecone, Weaviate) so the
  index survives restarts
- Add conversation memory for follow-up questions
- Support more file types (docx, HTML, csv)
- Add re-ranking of retrieved chunks for better precision

## Deploying

This app deploys easily for free on:
- **Streamlit Community Cloud** (streamlit.io/cloud) — connect your GitHub
  repo, set `GROQ_API_KEY` as a secret, deploy
- **Hugging Face Spaces** (choose the Streamlit SDK)

## License

MIT