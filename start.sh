#!/bin/bash
# Upload document chunks to Pinecone Vector DB
echo "Running ingest.py to upload embeddings to Pinecone..."
python ingest.py

# Start the FastAPI server on port 7860
echo "Starting FastAPI server..."
uvicorn app:app --host 0.0.0.0 --port 7860
