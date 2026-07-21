from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain.docstore.document import Document
from typing import List, Optional, Dict, Any
import logging
from config import Config
from src.utils import log_execution_time, get_system_stats

logger = logging.getLogger(__name__)

class VectorStoreManager:
    def __init__(self, persist_directory: str = None):
        self.persist_directory = persist_directory or str(Config.VECTOR_DB_DIR)
        self.embeddings = OllamaEmbeddings(
            model=Config.EMBEDDING_MODEL,
            base_url=Config.OLLAMA_HOST
        )
        self.vector_store = None
        
    @log_execution_time
    def create_vector_store(self, documents: List[Document], collection_name: str = None) -> Chroma:
        """Create a new vector store from documents"""
        collection_name = collection_name or Config.COLLECTION_NAME
        
        logger.info(f"Creating vector store with {len(documents)} documents")
        logger.info(f"System stats: {get_system_stats()}")
        
        self.vector_store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=collection_name
        )
        
        # Persist to disk
        self.vector_store.persist()
        logger.info(f"Vector store persisted to {self.persist_directory}")
        
        return self.vector_store
    
    @log_execution_time
    def load_vector_store(self, collection_name: str = None) -> Chroma:
        """Load existing vector store from disk"""
        collection_name = collection_name or Config.COLLECTION_NAME
        
        self.vector_store = Chroma(
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name=collection_name
        )
        
        logger.info(f"Loaded vector store from {self.persist_directory}")
        return self.vector_store
    
    @log_execution_time
    def add_documents(self, documents: List[Document]) -> None:
        """Add new documents to existing vector store"""
        if not self.vector_store:
            self.load_vector_store()
            
        self.vector_store.add_documents(documents)
        self.vector_store.persist()
        logger.info(f"Added {len(documents)} documents to vector store")
    
    @log_execution_time
    def similarity_search(self, query: str, k: int = None) -> List[Document]:
        """Search for similar documents"""
        if not self.vector_store:
            self.load_vector_store()
            
        k = k or Config.MAX_RETRIEVAL_DOCS
        results = self.vector_store.similarity_search(query, k=k)
        
        logger.info(f"Found {len(results)} similar documents for query: {query[:50]}...")
        return results
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector collection"""
        if not self.vector_store:
            self.load_vector_store()
            
        collection = self.vector_store._collection
        return {
            "collection_name": collection.name,
            "count": collection.count(),
            "metadata": collection.metadata
        }