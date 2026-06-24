"""
Step 2: Ask questions against your indexed documents using local Phi-3 (via Ollama) or Groq API, 
retrieving context from Pinecone Vector Database.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file locally
load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore
from langchain_core.prompts import ChatPromptTemplate
# pyrefly: ignore [missing-import]
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "Groq/llama-3.1-8b-instant"
PINECONE_INDEX_NAME = "rag-index"

PROMPT = ChatPromptTemplate.from_template(
    """You are a helpful assistant representing Abdulrazaq's portfolio.
Answer the question using the context below naturally without referring to "context A", "context B" etc.
If the context doesn't contain the answer, say: "I don't have that specific detail, but you can check Abdulrazaq's latest work at GitHub: https://github.com/razaq090/ or LinkedIn: www.linkedin.com/in/abdul-razaq-656b3331b"
When mentioning skills or projects always add his profile links at the end.
Context:
{context}

Question: {question}

Answer:"""
)


def format_docs(docs):
    return "\n\n".join(d.page_content for d in docs)


def build_chain():
    # Load Embeddings
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    
    # Connect to Pinecone Index
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=PINECONE_INDEX_NAME, 
        embedding=embeddings
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    # Load LLM
    groq_api_key = os.environ.get("GROQ_API_KEY", "")
    llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.2, api_key=groq_api_key)

    # Build RAG Chain
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return chain


def main():
    chain = build_chain()
    print("RAG ready. Ask a question (or type 'exit').\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        answer = chain.invoke(q)
        print(f"\nLlama 3 (Groq): {answer}\n")


if __name__ == "__main__":
    main()
