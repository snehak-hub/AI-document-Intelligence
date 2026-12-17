
import time

from google import genai

from backend.config import GOOGLE_API_KEY
from backend.services.retriever import search_documents


# Check API key
if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY is missing. Check your .env file."
    )


# Initialize Gemini
client = genai.Client(api_key=GOOGLE_API_KEY)


def generate_answer(question: str, top_k: int = 3):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # Step 1: Retrieve relevant chunks from ChromaDB
    chunks = search_documents(question, top_k)

    if not chunks:
        return {
            "question": question,
            "answer": "I couldn't find relevant information in your uploaded documents.",
            "sources": []
        }

    # Step 2: Prepare document context
    context = "\n\n".join(
        f"""
Filename: {chunk['metadata'].get('filename')}
Page: {chunk['metadata'].get('page_number')}

Content:
{chunk['content']}
"""
        for chunk in chunks
    )

    # Step 3: Prepare Gemini prompt
    prompt = f"""
You are an AI Document Intelligence Assistant.

Answer the user's question using ONLY the document context below.

Rules:
1. Do not invent information.
2. If information is missing, say so clearly.
3. Give simple and accurate answers.
4. Use the document context as your source.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    # Step 4: Call Gemini with retry logic
    response = None

    for attempt in range(3):

        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )

            break

        except Exception as error:

            error_message = str(error)

            temporary_error = any(
                code in error_message
                for code in [
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED"
                ]
            )

            if not temporary_error:
                raise

            if attempt == 2:
                raise RuntimeError(
                    "Gemini is temporarily busy. Please try again later."
                ) from error

            wait_time = 2 ** (attempt + 1)
            time.sleep(wait_time)

    # Step 5: Prepare source information
    sources = [
        {
            "filename": chunk["metadata"].get("filename"),
            "page_number": chunk["metadata"].get("page_number")
        }
        for chunk in chunks
    ]

    # Step 6: Return final answer
    return {
        "question": question,
        "answer": (
            response.text
            if response and response.text
            else "Gemini could not generate an answer."
        ),
        "sources": sources
    }
