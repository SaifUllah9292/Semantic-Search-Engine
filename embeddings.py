import json
import os
from sentence_transformers import SentenceTransformer


CACHE_PATH = "data/documents.json"
MODEL = "all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL)


def get_embedding(text: str) -> list[float]:
    embedding = model.encode(text)
    return embedding.tolist()


def embed_documents(documents: list[str]) -> list[list[float]]:
    return [get_embedding(doc) for doc in documents]


def save_embeddings(
    documents: list[str],
    embeddings: list[list[float]]
) -> None:
    data = [
        {"text": t, "embedding": e}
        for t, e in zip(documents, embeddings)
    ]

    with open(CACHE_PATH, "w") as f:
        json.dump(data, f)


def load_embeddings() -> tuple[list[str], list[list[float]]]:
    with open(CACHE_PATH) as f:
        data = json.load(f)

    return (
        [d["text"] for d in data],
        [d["embedding"] for d in data]
    )


def get_or_create_embeddings(
    documents: list[str]
) -> list[list[float]]:

    if os.path.exists(CACHE_PATH):
        cached_docs, cached_embeddings = load_embeddings()

        if cached_docs == documents:
            return cached_embeddings

    embeddings = embed_documents(documents)
    save_embeddings(documents, embeddings)

    return embeddings