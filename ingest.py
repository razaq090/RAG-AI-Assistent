"""
Step 1: Ingest documents -> chunk -> embed -> upsert to Pinecone.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file locally
load_dotenv()

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore

DOCS_DIR = "documents"
EMBED_MODEL = "all-MiniLM-L6-v2"
PINECONE_INDEX_NAME = "rag-index"


def load_single_document(path):
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    elif path.lower().endswith((".txt", ".md")):
        return TextLoader(path, encoding="utf-8").load()
    return []


def main():
    import sys

    # Ensure Pinecone API key is set
    if not os.environ.get("PINECONE_API_KEY"):
        print("Error: PINECONE_API_KEY environment variable is not set.")
        return

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    target_file = None
    if len(sys.argv) > 1:
        target_file = sys.argv[1]

    docs = []
    if target_file:
        norm_path = os.path.normpath(target_file)
        if os.path.exists(norm_path):
            print(f"Loading specified file: {norm_path}...")
            docs = load_single_document(norm_path)
        else:
            print(f"Error: Specified file does not exist: {norm_path}")
            return
    else:
        if not os.path.exists(DOCS_DIR):
            print(f"Error: documents directory '{DOCS_DIR}' not found.")
            return

        print("Scanning documents directory...")
        for fname in os.listdir(DOCS_DIR):
            path = os.path.join(DOCS_DIR, fname)
            if os.path.isfile(path) and fname.lower().endswith((".pdf", ".txt", ".md")):
                print(f"Loading {path}...")
                docs.extend(load_single_document(path))

    if not docs:
        print("No content loaded.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split content into {len(chunks)} chunks. Upserting to Pinecone...")

    # Upsert to Pinecone (will automatically use PINECONE_API_KEY from environment)
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=PINECONE_INDEX_NAME
    )
    
    print(f"Done. Vectors uploaded to Pinecone index: {PINECONE_INDEX_NAME}")


if __name__ == "__main__":
    main()
