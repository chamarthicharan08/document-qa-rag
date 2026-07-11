"""
query.py
Takes a user question, retrieves relevant chunks from the vector store,
builds a grounded prompt, and calls the Groq API to generate an answer.
Groq offers a free tier and runs open models (Llama) at very high speed.
"""

import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY
the provided context from the user's documents. If the answer isn't in the
context, say you don't know based on the provided documents. Always mention
which source file(s) you used."""


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context_blocks = []
    for chunk in retrieved_chunks:
        context_blocks.append(f"[Source: {chunk['source']}]\n{chunk['text']}")
    context = "\n\n---\n\n".join(context_blocks)
    return f"""Context from documents:
{context}

Question: {question}

Answer the question using only the context above."""


def answer_question(question: str, vectorstore, top_k: int = 4) -> dict:
    retrieved = vectorstore.search(question, top_k=top_k)
    if not retrieved:
        return {"answer": "No documents indexed yet. Upload some first.", "sources": []}

    prompt = build_prompt(question, retrieved)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=1000,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    answer_text = response.choices[0].message.content
    sources = sorted(set(chunk["source"] for chunk in retrieved))
    return {"answer": answer_text, "sources": sources, "retrieved_chunks": retrieved}