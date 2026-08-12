import json
import os
import numpy as np
from datetime import datetime
from embeddings import get_embedding
from similarity import cosine_similarity

HISTORY_PATH = "results/search_history.json"


def semantic_search(
    query: str,
    documents: list[str],
    embeddings: list[list[float]],
    top_k: int = 3,
    threshold: float = 0.50,
) -> list[dict]:
    query_embedding = np.array(get_embedding(query))

    scored = [
        {"text": doc, "score": cosine_similarity(query_embedding, np.array(emb))}
        for doc, emb in zip(documents, embeddings)
    ]

    results = sorted(
        [r for r in scored if r["score"] >= threshold],
        key=lambda x: x["score"],
        reverse=True,
    )[:top_k]

    _save_history(query, results)
    return results


def _save_history(query: str, results: list[dict]) -> None:
    history = []
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            history = json.load(f)

    history.append({
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "results": [{"text": r["text"], "score": round(r["score"], 4)} for r in results],
    })

    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
