"""
Optional: expose the RAG pipeline as a FastAPI endpoint.
Run: uvicorn app:app --reload --port 8002
(8002 so it doesn't collide with your FYP app on 8001)
"""

from fastapi import FastAPI
from pydantic import BaseModel
from rag import build_chain

app = FastAPI(title="Phi-3 RAG API")
chain = build_chain()


class ChatRequest(BaseModel):
    query: str


@app.post("/chat")
def chat(request: ChatRequest):
    # Invoke the RAG chain to get the clean string answer
    answer = chain.invoke(request.query)
    
    # Return exactly the clean JSON structure required for the frontend
    return {
        "answer": answer,
        "sources": []
    }


@app.get("/health")
def health():
    return {"status": "ok"}
