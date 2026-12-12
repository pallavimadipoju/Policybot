import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()

DATA_DIR = "data"
CHUNK_SIZE = 500
OVERLAP = 100
TOP_K = 5

# which data folders each role can read
ROLE_ACCESS = {
    "employee": ["employee"],
    "hr": ["employee", "hr"],
    "admin": ["employee", "hr", "admin"],
}

# HuggingFace open embedding model
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Grok (xAI) is OpenAI-compatible
# llm = OpenAI(api_key=os.getenv("GROK_API_KEY"), base_url="https://api.x.ai/v1")
# GROK_MODEL = os.getenv("GROK_MODEL", "grok-3-mini")
llm = OpenAI(api_key=os.getenv("GROK_API_KEY"), base_url="https://api.groq.com/openai/v1")
GROK_MODEL = os.getenv("GROK_MODEL", "openai/gpt-oss-120b")

indexes = {}   # folder -> (faiss_index, chunks)
cache = {}     # (role, question) -> answer


def chunk_text(text):
    """Split text into 500-char pieces with 100-char overlap."""
    step = CHUNK_SIZE - OVERLAP
    chunks = []
    for i in range(0, len(text), step):
        piece = text[i:i + CHUNK_SIZE].strip()
        if piece:
            chunks.append(piece)
    return chunks


def embed(texts):
    vectors = embedder.encode(texts, normalize_embeddings=True)
    return np.array(vectors, dtype="float32")


def build_indexes():
    """Run once at startup: one FAISS index per data folder."""
    for folder in os.listdir(DATA_DIR):
        folder_path = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(folder_path):
            continue

        chunks = []
        for file in os.listdir(folder_path):
            if file.endswith(".txt"):
                with open(os.path.join(folder_path, file), encoding="utf-8") as f:
                    for c in chunk_text(f.read()):
                        chunks.append(f"[{file}] {c}")

        if not chunks:
            continue

        vectors = embed(chunks)
        index = faiss.IndexFlatIP(vectors.shape[1])  # cosine similarity
        index.add(vectors)
        indexes[folder] = (index, chunks)
        print(f"Indexed {len(chunks)} chunks from '{folder}'")


def search(question, role):
    """Search only the folders this role is allowed to read."""
    q_vec = embed([question])
    results = []
    for folder in ROLE_ACCESS[role]:
        if folder not in indexes:
            continue
        index, chunks = indexes[folder]
        scores, ids = index.search(q_vec, min(TOP_K, len(chunks)))
        for score, i in zip(scores[0], ids[0]):
            results.append((float(score), chunks[i]))

    results.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in results[:TOP_K]]


def ask(question, role):
    key = (role, question.lower().strip())   # cache is role based

    if key in cache:
        return {"answer": cache[key], "from_cache": True}

    chunks = search(question, role)
    if not chunks:
        return {"answer": "No documents available for your role.", "from_cache": False}

    context = "\n\n".join(chunks)
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )

    response = llm.chat.completions.create(
        model=GROK_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.choices[0].message.content

    cache[key] = answer
    return {"answer": answer, "from_cache": False}