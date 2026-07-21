from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from typing import List, Optional, Dict
import logging
from pathlib import Path
from src.utils import log_execution_time, get_system_stats
from config import Config
import os

logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        self.supported_extensions = ['.pdf', '.txt', '.md']
        
    @log_execution_time
    def load_documents(self, directory: Path) -> List[Document]:
        """Load all supported documents from a directory"""
        documents = []
        
        for file_path in directory.iterdir():
            if file_path.suffix.lower() in self.supported_extensions:
                try:
                    docs = self._load_single_document(file_path)
                    documents.extend(docs)
                    logger.info(f"Loaded {file_path.name} with {len(docs)} pages/chunks")
                except Exception as e:
                    logger.error(f"Error loading {file_path.name}: {e}")
        
        logger.info(f"Total documents loaded: {len(documents)}")
        return documents
    
    def _load_single_document(self, file_path: Path) -> List[Document]:
        """Load a single document based on its extension"""
        if file_path.suffix.lower() == '.pdf':
            loader = PyPDFLoader(str(file_path))
            docs = loader.load()
            # Add metadata
            for doc in docs:
                doc.metadata.update({
                    "source": file_path.name,
                    "file_path": str(file_path),
                    "type": "pdf"
                })
            return docs
        else:
            # Handle txt, md files
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            doc = Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "file_path": str(file_path),
                    "type": file_path.suffix[1:]
                }
            )
            return [doc]
    
    @log_execution_time
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        chunks = self.text_splitter.split_documents(documents)
        
        # Add chunk metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "chunk_index": i,
                "chunk_total": len(chunks)
            })
        
        logger.info(f"Split into {len(chunks)} chunks")
        logger.info(f"System stats: {get_system_stats()}")
        return chunks
    
    def process_documents(self, directory: Path) -> List[Document]:
        """Complete document processing pipeline"""
        docs = self.load_documents(directory)
        chunks = self.split_documents(docs)
        return chunks