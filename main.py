from data import DOCUMENTS
from embeddings import get_embedding, get_or_create_embeddings
from similarity import cosine_similarity
from search import semantic_search
import numpy as np


def demo_similarity_tests():
    print("\n--- Cosine Similarity Math Tests ---")
    a, b = np.array([1, 2, 3]), np.array([1, 2, 3])
    print(f"[1,2,3] vs [1,2,3]  → {cosine_similarity(a, b):.4f}  (expect ~1.0)")
    a, b = np.array([1, 2, 3]), np.array([-1, -2, -3])
    print(f"[1,2,3] vs [-1,-2,-3] → {cosine_similarity(a, b):.4f}  (expect ~-1.0)")

    print("\n--- Sentence Similarity Tests ---")
    pairs = [
        ("I love programming in Python.", "Python is my favorite programming language."),
        ("I love programming in Python.", "I like playing football."),
    ]
    for s1, s2 in pairs:
        e1, e2 = np.array(get_embedding(s1)), np.array(get_embedding(s2))
        score = cosine_similarity(e1, e2)
        print(f"  '{s1}'\n  '{s2}'\n  Similarity: {score:.4f}\n")

    sample = get_embedding(DOCUMENTS[0])
    print(f"Embedding dimension : {len(sample)}")
    print(f"First 10 values     : {[round(v, 4) for v in sample[:10]]}\n")


def run_cli(embeddings):
    print("\n====================================")
    print("🔎 Tiny Semantic Search")
    print("====================================")
    print(f"Documents: {len(DOCUMENTS)}")
    print("Type 'quit' to exit.\n")

    while True:
        query = input("Enter your query:\n> ").strip()
        if query.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not query:
            continue

        results = semantic_search(query, DOCUMENTS, embeddings)

        if not results:
            print("\nNo results above similarity threshold (0.50).\n")
            continue

        print("\nTop Results")
        print("-----------")
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['text']}")
            print(f"   Similarity: {r['score']:.4f}\n")


if __name__ == "__main__":
    print("Loading / generating embeddings...")
    embeddings = get_or_create_embeddings(DOCUMENTS)

    demo_similarity_tests()
    run_cli(embeddings)
