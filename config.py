import os
from dotenv import load_dotenv
from pathlib import Path
from typing import List

load_dotenv()

class Config:
    BASE_DIR = Path(__file__).parent
    
    # Support multiple document directories
    DOCS_DIRS = [
        BASE_DIR / "data/documents",
        BASE_DIR / "data/other_docs",  # Add your other folder here
        BASE_DIR / "data/documentation",  # Add another folder
        # Add as many as you need
    ]
    
    # Or use a single DOCS_DIR with environment variable
    DOCS_DIR = BASE_DIR / os.getenv("DOCS_DIR", "./data/documents")
    
    VECTOR_DB_DIR = BASE_DIR / os.getenv("CHROMA_PERSIST_DIR", "./vector_db")
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:e4b")
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embeddinggemma")
    CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
    COLLECTION_NAME = "rag_documents"
    MAX_RETRIEVAL_DOCS = 5
    TEMPERATURE = 0.7
    
    # Create all directories if they don't exist
    for dir_path in DOCS_DIRS:
        dir_path.mkdir(parents=True, exist_ok=True)
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)