
import uuid
import chromadb

from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction
)

from backend.config import CHROMA_DIR


# Initialize the embedding model
embedding_function = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)


# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)


# Create or connect to collection
collection = client.get_or_create_collection(
    name="document_collection",
    embedding_function=embedding_function,
    metadata={"description": "PDF document embeddings"}
)


def store_chunks(chunks, document_id, original_filename):
    """
    Store PDF text chunks and their embeddings in ChromaDB.
    """

    if not chunks:
        raise ValueError("No chunks available to store.")

    documents = []
    metadatas = []
    ids = []

    for chunk in chunks:
        documents.append(chunk.page_content)

        metadatas.append({
            "document_id": document_id,
            "filename": original_filename,
            "page_number": chunk.metadata.get("page", 0) + 1
        })

        ids.append(str(uuid.uuid4()))

    # ChromaDB generates embeddings automatically
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    return len(ids)
