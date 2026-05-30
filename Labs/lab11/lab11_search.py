import numpy as np


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Computes the cosine similarity between two 1D vectors.
    """
    ### TODO: Implement basic cosine similarity (Optional helper, but good practice)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)


def vector_search(
    query_emb: np.ndarray, doc_embs: np.ndarray, k: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Finds the top-K most similar documents to the query using cosine similarity.

    Args:
        query_emb (np.ndarray): 1D array of shape (D,) representing the query embedding.
        doc_embs (np.ndarray): 2D array of shape (N, D) representing document embeddings.
        k (int): The number of top documents to retrieve.

    Returns:
        tuple: (top_k_indices, top_k_scores)
    """
    ### TODO: Implement Vector Search
    # 1. Normalize the query vector and document vectors.
    #    Hint: Add a small epsilon (1e-10) to the norm to avoid division by zero.
    # 2. Compute similarity scores using dot product (since vectors are normalized).
    #    Hint: Use np.dot for matrix multiplication.
    # 3. Extract the indices of the top-K scores.
    #    Hint: np.argsort sorts in ascending order. You need the highest scores.
    # 4. Return the indices and the corresponding scores.
    query_norm = np.linalg.norm(query_emb)
    doc_norms = np.linalg.norm(doc_embs, axis=1)

    if query_norm == 0 or np.any(doc_norms == 0):
        raise ValueError("One or more vectors have zero norm.")

    query_normalized = query_emb / (query_norm + 1e-10)
    doc_normalized = doc_embs / (doc_norms.reshape(-1, 1) + 1e-10)

    scores = np.dot(doc_normalized, query_normalized)

    top_k_indices = np.argsort(scores)[::-1][:k]
    top_k_scores = scores[top_k_indices]

    return top_k_indices, top_k_scores


if __name__ == "__main__":
    print("=" * 60)
    print("Lab 11: Task 2 - Simple Vector Search")
    print("=" * 60)

    # Generate some dummy embeddings
    np.random.seed(42)
    D = 128  # Embedding dimension
    N = 1000  # Number of documents

    doc_embeddings = np.random.randn(N, D)
    query_embedding = np.random.randn(D)

    # Inject a highly similar document manually
    target_idx = 42
    doc_embeddings[target_idx] = query_embedding * 0.9 + np.random.randn(D) * 0.1

    print(f"Searching across {N} documents for top 3 matches...")

    try:
        top_indices, top_scores = vector_search(query_embedding, doc_embeddings, k=3)

        print("\nResults:")
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores), 1):
            print(f"Rank {rank}: Document {idx:03d} (Score: {score:.4f})")

        assert top_indices[0] == target_idx, (
            "Failed to retrieve the most similar document!"
        )
        print("\nVector search test passed!")
    except Exception as e:
        print(f"\nTask 2 Not Implemented or Error: {e}")
