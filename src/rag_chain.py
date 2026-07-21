from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from src.vector_store import VectorStoreManager
from config import Config
import logging
from typing import Optional, Dict, Any

logger = logging.getLogger(__name__)

class RAGAssistant:
    def __init__(self, vector_store_manager: Optional[VectorStoreManager] = None):
        self.vector_manager = vector_store_manager or VectorStoreManager()
        self.llm = Ollama(
            model=Config.LLM_MODEL,
            base_url=Config.OLLAMA_HOST,
            temperature=Config.TEMPERATURE
        )
        self.qa_chain = None
        self._setup_chain()
    
    def _setup_chain(self) -> None:
        """Setup the QA chain with custom prompt"""
        template = """You are a helpful AI assistant. Use the following pieces of context to answer the question at the end.
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        
        Context: {context}
        
        Question: {question}
        
        Answer: """
        
        prompt = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_manager.vector_store.as_retriever(
                search_kwargs={"k": Config.MAX_RETRIEVAL_DOCS}
            ),
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True
        )
    
    def query(self, question: str, return_sources: bool = False) -> Dict[str, Any]:
        """Query the RAG system"""
        try:
            result = self.qa_chain.invoke({"query": question})
            
            response = {
                "answer": result["result"],
                "source_documents": result["source_documents"] if return_sources else None
            }
            
            logger.info(f"Query: {question[:50]}...")
            logger.info(f"Answer length: {len(response['answer'])} chars")
            
            return response
            
        except Exception as e:
            logger.error(f"Error during query: {e}")
            return {
                "answer": f"Error: {str(e)}",
                "source_documents": None
            }