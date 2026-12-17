
import os
from pathlib import Path
from dotenv import load_dotenv

# Main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")

# Read Gemini API key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Document storage directory
DOCUMENTS_DIR = BASE_DIR / "documents"

# ChromaDB storage directory
CHROMA_DIR = BASE_DIR / "chroma_db"

# Create directories if they do not exist
DOCUMENTS_DIR.mkdir(exist_ok=True)
CHROMA_DIR.mkdir(exist_ok=True)
