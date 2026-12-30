from contextlib import asynccontextmanager

from fastapi import FastAPI
from src.service import RetrievalService

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field
from fastapi import Request

class SearchResult(BaseModel):
    id: int
    text: str
    score: float

class SearchResponse(BaseModel):
    query: str
    method: str
    latency_ms: float
    reranked: bool
    results: list[SearchResult]

class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1000)

    k: int = Field(default=5, ge=1, le=50)

    method: Literal[
        "sbert",
        "cross_encoder",
        "adaptive"
    ] = "adaptive"


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading retrieval system...")

    app.state.service = RetrievalService()

    print("Retrieval system ready.")

    try:
        yield

    finally:
        del app.state.service


app = FastAPI(title="Duplicate Question Retrieval API", version="1.0.0", lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest, request: Request):

    service = request.app.state.service

    return service.search(query=body.query, k=body.k, method=body.method)

@app.get("/methods")
def methods(request: Request):
    service = request.app.state.service

    return {"methods": list(service.retrievers.keys())}


@app.get("/stats")
def stats(request: Request):
    service = request.app.state.service

    return {
        "corpus_size": len(service.corpus),
        "embedding_dimension": service.sbert.embeddings.shape[1]
    }