#!/bin/bash
# setup.sh

echo "Setting up RAG Assistant..."

# Create directory structure
mkdir -p data/documents vector_db src

# Install dependencies
pip install -r requirements.txt

# Pull Ollama models
echo "Pulling LLM model..."
ollama pull gemma4:e4b

echo "Pulling embedding model..."
ollama pull embeddinggemma

# Verify models
echo "Verifying models..."
ollama list

echo "Setup complete! Place your documents in ./data/documents/"