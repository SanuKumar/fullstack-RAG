from fastapi import FastAPI
from fastapi.responses import JSONResponse
from src.rag import get_answers_and_docs

app = FastAPI(
    title="Rag API",
    description="A simple RAG API",
    version="0.1"
)


@app.post("/chat", description="Chat with the RAG system")
def chat(message: str):
    response = get_answers_and_docs(message)
    response_context = {
        "question": message,
        "answer": response["answer"],
        "documents": [docs.dict() for docs in response["context"]]
    }
    return JSONResponse(content=response_context, status_code=200)
