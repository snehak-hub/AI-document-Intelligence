
from backend.services.vector_store import collection


def search_documents(query: str, top_k: int = 3):
    """
    Search ChromaDB for the most relevant document chunks.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # Do not request more results than available chunks
    top_k = min(top_k, total_chunks)

    # Search ChromaDB
    results = collection.query(
        query_texts=[query],
        n_results=top_k
    )

    retrieved_chunks = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    ids = results.get("ids", [[]])[0]

    for index, document in enumerate(documents):
        retrieved_chunks.append({
            "chunk_id": ids[index],
            "content": document,
            "metadata": metadatas[index],
            "distance": distances[index]
        })

    return retrieved_chunks
