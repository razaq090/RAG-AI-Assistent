"""
Step 1: Ingest documents -> chunk -> embed -> save FAISS index.
Run this whenever you add or update files in the documents/ folder.
"""

import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

DOCS_DIR = "documents"
INDEX_DIR = "faiss_index"
EMBED_MODEL = "all-MiniLM-L6-v2"


def load_single_document(path):
    if path.lower().endswith(".pdf"):
        return PyPDFLoader(path).load()
    elif path.lower().endswith((".txt", ".md")):
        return TextLoader(path, encoding="utf-8").load()
    return []


def main():
    import sys

    # 1. Determine which files to process
    target_file = None
    if len(sys.argv) > 1:
        target_file = sys.argv[1]

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    # 2. Check if we want to run incrementally
    vectorstore = None
    existing_sources = set()

    if os.path.exists(INDEX_DIR):
        print(f"Loading existing FAISS index from {INDEX_DIR}...")
        try:
            vectorstore = FAISS.load_local(
                INDEX_DIR, embeddings, allow_dangerous_deserialization=True
            )
            # Retrieve already indexed source file paths (normalized)
            for doc in vectorstore.docstore._dict.values():
                src = doc.metadata.get("source")
                if src:
                    existing_sources.add(os.path.normpath(src))
        except Exception as e:
            print(f"Warning: could not load existing index: {e}")

    # 3. Load new or all documents
    docs = []
    if target_file:
        # User specified a specific file to index
        norm_path = os.path.normpath(target_file)
        if os.path.exists(norm_path):
            print(f"Loading specified file: {norm_path}...")
            docs = load_single_document(norm_path)
        else:
            print(f"Error: Specified file does not exist: {norm_path}")
            return
    else:
        # Scan documents directory
        if not os.path.exists(DOCS_DIR):
            print(f"Error: documents directory '{DOCS_DIR}' not found.")
            return

        print("Scanning documents directory...")
        all_files = []
        for fname in os.listdir(DOCS_DIR):
            path = os.path.join(DOCS_DIR, fname)
            if os.path.isfile(path) and fname.lower().endswith((".pdf", ".txt", ".md")):
                all_files.append(path)

        # Filter files that are already indexed if index exists
        files_to_load = []
        for path in all_files:
            norm_path = os.path.normpath(path)
            if norm_path in existing_sources:
                print(f"Skipping already indexed file: {path}")
            else:
                files_to_load.append(path)

        if not files_to_load:
            if vectorstore:
                print("No new documents found. Vector store is up to date.")
                return
            else:
                print("No documents found to build a new index.")
                return

        print(f"Loading {len(files_to_load)} new document(s)...")
        for path in files_to_load:
            docs.extend(load_single_document(path))

    if not docs:
        print("No content loaded.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
    )
    chunks = splitter.split_documents(docs)
    print(f"Split new content into {len(chunks)} chunks.")

    if vectorstore:
        print("Adding new chunks to existing FAISS index...")
        vectorstore.add_documents(chunks)
    else:
        print("Building a new FAISS index from scratch...")
        vectorstore = FAISS.from_documents(chunks, embeddings)

    vectorstore.save_local(INDEX_DIR)
    print(f"Done. Index saved to ./{INDEX_DIR}")


if __name__ == "__main__":
    main()
