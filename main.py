#!/usr/bin/env python3
"""
RAG AI Assistant - Main Entry Point
"""

import sys
import logging
from pathlib import Path
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_chain import RAGAssistant
from config import Config
from src.utils import get_system_stats

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RAGApp:
    def __init__(self):
        self.processor = DocumentProcessor()
        self.vector_manager = VectorStoreManager()
        self.rag_assistant = None
        
    def initialize(self, force_rebuild: bool = False):
        """Initialize the RAG system"""
        logger.info("Initializing RAG Assistant...")
        logger.info(f"System stats: {get_system_stats()}")
        
        # Check if vector store exists
        if not Config.VECTOR_DB_DIR.exists() or force_rebuild:
            logger.info("Building vector store from documents...")
            chunks = self.processor.process_documents(Config.DOCS_DIR)
            self.vector_manager.create_vector_store(chunks)
        else:
            logger.info("Loading existing vector store...")
            self.vector_manager.load_vector_store()
        
        self.rag_assistant = RAGAssistant(self.vector_manager)
        logger.info("RAG Assistant initialized successfully!")
        
    def interactive_mode(self):
        """Run in interactive mode"""
        logger.info("Entering interactive mode (type 'exit' to quit)")
        print("\n" + "="*50)
        print("RAG Assistant ready! Ask me anything about your documents.")
        print("="*50 + "\n")
        
        while True:
            try:
                query = input("\n📝 Your question: ").strip()
                if query.lower() in ['exit', 'quit', 'q']:
                    break
                if not query:
                    continue
                    
                response = self.rag_assistant.query(query, return_sources=True)
                
                print("\n🤖 Answer:")
                print("-"*40)
                print(response["answer"])
                print("-"*40)
                
                if response["source_documents"]:
                    print("\n📚 Sources:")
                    for i, doc in enumerate(response["source_documents"][:3], 1):
                        source = doc.metadata.get('source', 'Unknown')
                        page = doc.metadata.get('page', 'N/A')
                        print(f"  {i}. {source} (Page {page})")
                
            except KeyboardInterrupt:
                print("\n\nInterrupted by user")
                break
            except Exception as e:
                logger.error(f"Error in interactive mode: {e}")
                print(f"Error: {e}")
    
    def batch_query(self, queries_file: str):
        """Process queries from a file"""
        queries_path = Path(queries_file)
        if not queries_path.exists():
            logger.error(f"Queries file not found: {queries_file}")
            return
            
        with open(queries_path, 'r') as f:
            queries = [q.strip() for q in f.readlines() if q.strip()]
        
        logger.info(f"Processing {len(queries)} queries from {queries_file}")
        
        results = []
        for i, query in enumerate(queries, 1):
            logger.info(f"Processing query {i}/{len(queries)}")
            response = self.rag_assistant.query(query, return_sources=True)
            results.append({
                "query": query,
                "answer": response["answer"],
                "sources": [doc.metadata.get('source', 'Unknown') for doc in response["source_documents"][:3]]
            })
        
        # Save results
        output_path = Path("query_results.txt")
        with open(output_path, 'w') as f:
            for result in results:
                f.write(f"Q: {result['query']}\n")
                f.write(f"A: {result['answer']}\n")
                f.write(f"Sources: {', '.join(result['sources'])}\n")
                f.write("-"*50 + "\n")
        
        logger.info(f"Results saved to {output_path}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG AI Assistant")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild vector store")
    parser.add_argument("--queries", type=str, help="Path to queries file for batch processing")
    parser.add_argument("--stats", action="store_true", help="Show system statistics")
    
    args = parser.parse_args()
    
    app = RAGApp()
    
    try:
        app.initialize(force_rebuild=args.rebuild)
        
        if args.stats:
            print("System Statistics:")
            print(f"Vector Store: {app.vector_manager.get_collection_stats()}")
            print(f"System Stats: {get_system_stats()}")
            return
            
        if args.queries:
            app.batch_query(args.queries)
        else:
            app.interactive_mode()
            
    except Exception as e:
        logger.error(f"Application error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()