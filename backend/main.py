
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from backend.config import DOCUMENTS_DIR
from backend.services.document_processor import process_pdf
from backend.services.vector_store import store_chunks
from backend.services.retriever import search_documents
from backend.services.answer_generator import generate_answer


app = FastAPI(
    title="AI Document Intelligence API",
    description="PDF processing and RAG application",
    version="1.0.0"
)


# Request models
class SearchRequest(BaseModel):
    query: str
    top_k: int = 3


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "AI Document Intelligence API is running"
    }


# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# PDF upload endpoint
@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    # Check file type
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    # Generate unique filename
    unique_filename = f"{uuid.uuid4().hex}.pdf"
    file_path = DOCUMENTS_DIR / unique_filename

    try:
        # Save uploaded PDF
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Extract and split PDF text
        chunks = process_pdf(str(file_path))

        # Store chunks in ChromaDB
        stored_count = store_chunks(
            chunks=chunks,
            document_id=unique_filename,
            original_filename=file.filename
        )

        return {
            "stored_chunks": stored_count,
            "message": "PDF uploaded and stored in ChromaDB successfully"
        }

    except ValueError as error:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        file_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail=f"PDF processing failed: {str(error)}"
        )

    finally:
        await file.close()


# Document search endpoint
@app.post("/documents/search")
def search_document(request: SearchRequest):

    try:
        results = search_documents(
            query=request.query,
            top_k=request.top_k
        )

        return {
            "query": request.query,
            "total_results": len(results),
            "results": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Search failed: {str(error)}"
        )


# Gemini-powered question-answering endpoint
@app.post("/documents/ask")
def ask_document(request: QuestionRequest):

    try:
        result = generate_answer(
            question=request.question,
            top_k=request.top_k
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Answer generation failed: {str(error)}"
        )
