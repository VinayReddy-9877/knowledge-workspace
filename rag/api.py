"""API endpoints for document search and workspace management."""

import hmac
import json
import math
import os
import time
from datetime import date
from functools import partial
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, field_validator

from rag.generation import answer
from rag.retrieval import retrieve
from rag.store import PostgresStore
from rag.workspace import database, router as workspace_router

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")

app = FastAPI(title="Knowledge Workspace")


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    as_of: date | None = None
    regulator: str | None = None
    historical: bool = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        question = value.strip()
        if not question:
            raise ValueError("Question cannot be blank")
        return question


def identity(token: str | None) -> tuple[str, str]:
    """Identify the tenant and role associated with an API key."""
    if not token:
        raise HTTPException(401, "Invalid API key")

    try:
        api_keys = json.loads(os.getenv("RAG_API_KEYS", "{}"))
    except json.JSONDecodeError:
        raise HTTPException(503, "Authentication configuration is invalid") from None

    if not isinstance(api_keys, dict):
        raise HTTPException(503, "Authentication configuration is invalid")

    for api_key, scope in api_keys.items():
        if not hmac.compare_digest(api_key.encode(), token.encode()):
            continue
        if not isinstance(scope, dict):
            raise HTTPException(503, "Authentication configuration is invalid")

        tenant = scope.get("tenant")
        role = scope.get("role")
        if not isinstance(tenant, str) or not tenant.strip():
            raise HTTPException(503, "Invalid tenant configuration")
        if not isinstance(role, str) or not role.strip():
            raise HTTPException(503, "Invalid role configuration")
        return tenant, role

    raise HTTPException(401, "Invalid API key")


def retrieval_config():
    mode = os.getenv("RAG_RETRIEVAL_MODE", "hybrid").strip()
    strategy = os.getenv("RAG_CHUNK_STRATEGY", "structure").strip()
    model = os.getenv("RAG_EMBED_MODEL", "hash").strip()
    reranker = os.getenv("RAG_RERANKER", "").strip() or None

    if mode not in {"dense", "bm25", "hybrid"}:
        raise HTTPException(503, "Invalid retrieval mode")
    if strategy not in {"fixed", "structure", "parent_child", "contextual"}:
        raise HTTPException(503, "Invalid chunking strategy")
    if not model:
        raise HTTPException(503, "Embedding model is not configured")

    threshold = None
    score = os.getenv("RAG_MIN_RERANKER_SCORE", "").strip()
    if score:
        try:
            threshold = float(score)
        except ValueError:
            raise HTTPException(503, "Invalid relevance threshold") from None
        if not math.isfinite(threshold):
            raise HTTPException(503, "Invalid relevance threshold")
        if not reranker:
            raise HTTPException(503, "Relevance filtering requires a reranker")

    return {
        "mode": mode,
        "strategy": strategy,
        "model": model,
        "reranker": reranker,
        "min_reranker_score": threshold,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(body: Query, x_api_key: str | None = Header(default=None)):
    tenant, role = identity(x_api_key)
    config = retrieval_config()
    store = database()
    postgres = isinstance(store, PostgresStore)
    use_llm = os.getenv("RAG_USE_LLM") == "1"

    scope = {
        "tenant": tenant,
        "role": role,
        "as_of": (body.as_of or date.today()).isoformat(),
        "regulator": body.regulator,
        "historical": body.historical,
    }

    vector_ranker = None
    dense_backend = None
    if config["mode"] != "bm25":
        if config["model"] == "hash":
            dense_backend = "hash"
        elif postgres:
            if config["model"] != "sentence-transformers/all-MiniLM-L6-v2":
                raise HTTPException(503, "PostgreSQL vector search requires MiniLM-L6-v2")
            vector_ranker = partial(store.vector_rank, **scope)
            dense_backend = "pgvector"
        else:
            dense_backend = "numpy"

    start = time.perf_counter()
    # Use the same scope for document access and vector ranking.
    visible_blocks = store.visible(**scope)
    try:
        hits = retrieve(
            visible_blocks, body.question,
            vector_ranker=vector_ranker, **config,
        )
    except ValueError as error:
        if str(error) == "Document scope changed; retry the query":
            raise HTTPException(409, "Documents changed; retry the query") from None
        raise
    retrieval_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    result = answer(body.question, hits, use_llm=use_llm)
    generation_ms = (time.perf_counter() - start) * 1000

    result["retrieval_ms"] = round(retrieval_ms, 2)
    result["generation_ms"] = round(generation_ms, 2)
    result["retrieval_config"] = config
    result["retrieved_count"] = len(hits)
    result["storage_backend"] = "postgresql" if postgres else "sqlite"
    result["dense_backend"] = dense_backend
    return result


app.include_router(workspace_router)


