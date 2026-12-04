"""Workspace endpoints for document uploads and browsing."""

import csv
import hashlib
import io
import json
import os
import sqlite3
import tempfile
from datetime import date
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.ingest import parse_pdf
from rag.store import PostgresStore, Store


# SQLite remains usable when PostgreSQL dependencies are not installed.
try:
    from psycopg import IntegrityError as PostgresIntegrityError
except ImportError:
    PostgresIntegrityError = sqlite3.IntegrityError

INTEGRITY_ERRORS = (ValueError, sqlite3.IntegrityError, PostgresIntegrityError)

router = APIRouter(prefix="/workspace", tags=["Workspace"])
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 500_000
MAX_BLOCKS = 2000
REPORT_PATH = Path(__file__).resolve().parents[1] / "eval" / "smoke_results.json"


def current_user(x_api_key: str | None = Header(default=None)):
    # Reuse the application's existing API-key authentication.
    from rag.api import identity

    return identity(x_api_key)


def writer(user=Depends(current_user)):
    if user[1] != "admin":
        raise HTTPException(403, "An admin API key is required")
    return user


def storage_backend():
    backend = os.getenv("RAG_STORAGE", "sqlite").strip().lower()
    if backend not in {"sqlite", "postgresql"}:
        raise HTTPException(503, "Invalid storage backend")
    return backend


def database():
    if storage_backend() == "sqlite":
        return Store(os.getenv("RAG_DB", "data/index.db"))

    dsn = os.getenv("RAG_POSTGRES_DSN", "").strip()
    if not dsn:
        raise HTTPException(503, "PostgreSQL connection is not configured")
    try:
        return PostgresStore(dsn)
    except ImportError:
        raise HTTPException(503, "PostgreSQL driver is not installed") from None


class Block(BaseModel):
    id: str = Field(min_length=1, max_length=100)
    page: int | None = Field(default=None, ge=1)
    section: str = Field(default="", max_length=1000)
    kind: Literal["text", "table"] = "text"
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class DocumentUpload(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    title: str = Field(min_length=1, max_length=200)
    regulator: str = Field(min_length=1, max_length=100)
    issued: date
    access: Literal["all", "admin"] = "admin"
    blocks: list[Block] = Field(min_length=1, max_length=MAX_BLOCKS)


def safe_filename(filename):
    return Path(filename.replace("\\", "/")).name


def make_block(text, section, index, kind="text"):
    return {
        "id": f"b{index}", "page": None, "section": section,
        "kind": kind, "text": text,
    }


def parse_upload(filename, content):
    extension = Path(filename).suffix.lower()

    if extension == ".txt":
        text = content.decode("utf-8-sig").strip()
        paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
        return [make_block(part, "Text", i) for i, part in enumerate(paragraphs)]

    if extension == ".csv":
        text = content.decode("utf-8-sig")
        rows = list(csv.reader(io.StringIO(text)))
        if len(rows) < 2 or not rows[0]:
            raise ValueError("CSV must contain a header and at least one data row")
        header = rows[0]
        if any(len(row) != len(header) for row in rows):
            raise ValueError("CSV rows must have the same number of columns")

        def markdown_row(row):
            cells = [cell.replace("|", "\\|").replace("\n", " ").replace("\r", " ") for cell in row]
            return "| " + " | ".join(cells) + " |"

        # Repeat the header in each group so retrieved rows retain their meaning.
        blocks = []
        for start in range(1, len(rows), 25):
            lines = [markdown_row(header), markdown_row(["---"] * len(header))]
            lines.extend(markdown_row(row) for row in rows[start:start + 25])
            blocks.append(make_block("\n".join(lines), "Table", len(blocks), "table"))
        return blocks

    if extension == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("The file does not have a PDF header")
        # The temporary file is removed after Docling finishes extracting it.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "document.pdf"
            path.write_bytes(content)
            return parse_pdf(path)

    raise ValueError("Supported formats are TXT, CSV and PDF")


@router.get("/session")
def session(user=Depends(current_user)):
    tenant, role = user
    return {
        "tenant": tenant,
        "role": role,
        "can_upload": role == "admin",
        "embedding_model": os.getenv("RAG_EMBED_MODEL", "hash"),
        "reranker": os.getenv("RAG_RERANKER") or None,
        "llm_enabled": os.getenv("RAG_USE_LLM") == "1",
        "storage_backend": storage_backend(),
    }


@router.get("/documents")
def documents(user=Depends(current_user)):
    tenant, role = user
    rows = database().visible(tenant, role, historical=True)
    records = {}
    replaced_ids = {row["supersedes"] for row in rows if row["supersedes"]}

    for row in rows:
        document_id = row["doc_id"]
        if document_id not in records:
            records[document_id] = {
                "id": document_id,
                "title": row["title"],
                "regulator": row["regulator"],
                "issued": row["issued"],
                "source": row["source"],
                "supersedes": row["supersedes"],
                "status": "Superseded" if document_id in replaced_ids else "Current",
                "blocks": 0,
            }
        records[document_id]["blocks"] += 1

    return list(records.values())


@router.post("/preview")
def preview(file: UploadFile = File(...), user=Depends(writer)):
    filename = safe_filename(file.filename or "")
    content = file.file.read(MAX_UPLOAD_BYTES + 1)

    if not filename or not content:
        raise HTTPException(400, "Select a nonempty file")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The upload limit is 5 MB")

    try:
        blocks = parse_upload(filename, content)
    except ImportError:
        raise HTTPException(503, "Install Docling on the backend for PDF extraction") from None
    except (ValueError, csv.Error):
        raise HTTPException(422, "Could not parse the file. Check its format and UTF-8 encoding.") from None
    except Exception:
        raise HTTPException(422, "Document extraction failed") from None

    if not blocks or len(blocks) > MAX_BLOCKS:
        raise HTTPException(422, "No content extracted or too many blocks")
    if sum(len(block["text"]) for block in blocks) > MAX_TEXT_CHARS:
        raise HTTPException(422, "The extracted text exceeds the demo limit")

    return {"filename": filename, "blocks": blocks}


@router.post("/documents")
def add_document(body: DocumentUpload, user=Depends(writer)):
    tenant, _ = user
    blocks = [block.model_dump() for block in body.blocks]
    if sum(len(block["text"]) for block in blocks) > MAX_TEXT_CHARS:
        raise HTTPException(422, "The extracted text exceeds the demo limit")
    if not body.title.strip() or not body.regulator.strip():
        raise HTTPException(422, "Title and issuer cannot be blank")
    if body.issued > date.today():
        raise HTTPException(422, "Issue date cannot be in the future")
    if any(not block["text"].strip() for block in blocks):
        raise HTTPException(422, "Document blocks cannot be blank")

    # Tenant identity is taken from authentication, never from an upload field.
    document = {
        "tenant": tenant,
        "title": body.title.strip(),
        "regulator": body.regulator.strip(),
        "issued": body.issued.isoformat(),
        "role": body.access,
        "source": f"upload://{safe_filename(body.filename)}",
        "supersedes": None,
        "blocks": blocks,
    }
    content = json.dumps(document, sort_keys=True, ensure_ascii=False)
    document_id = "UPLOAD-" + hashlib.sha256(content.encode("utf-8")).hexdigest()
    document["id"] = document_id

    try:
        status = database().ingest(document)
    except INTEGRITY_ERRORS:
        raise HTTPException(422, "Invalid document metadata or blocks") from None

    return {"id": document_id, "status": status, "blocks": len(blocks)}


@router.delete("/documents/{document_id}")
def remove_document(document_id: str, user=Depends(writer)):
    tenant, role = user
    store = database()
    rows = store.visible(tenant, role, historical=True)

    allowed = any(
        row["doc_id"] == document_id and row["source"].startswith("upload://")
        for row in rows
    )
    if not document_id.startswith("UPLOAD-") or not allowed:
        raise HTTPException(404, "Uploaded document not found")
    try:
        deleted = store.delete(tenant, document_id)
    except INTEGRITY_ERRORS:
        raise HTTPException(409, "This document is protected by a version link") from None
    if not deleted:
        raise HTTPException(404, "Uploaded document not found")
    return {"deleted": deleted}


@router.get("/evaluation")
def evaluation(
    user=Depends(current_user),
    benchmark: Literal["smoke", "neural", "reranked"] = "smoke",
):
    reports = {
        "smoke": REPORT_PATH,
        "neural": REPORT_PATH.with_name("neural_results.json"),
        "reranked": REPORT_PATH.with_name("reranked_results.json"),
    }
    path = reports[benchmark]

    if not path.is_file():
        raise HTTPException(404, "Run the selected evaluation first")

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["dataset"] != "fictional smoke fixture; not held-out":
            raise ValueError("Not a public demo report")

        # Expose aggregate metrics only, not individual benchmark queries.
        fields = (
            "config", "total_questions", "answerable", "unanswerable",
            "recall_at_k", "mrr_at_k", "ndcg_at_k", "table_recall",
            "multi_hop_recall", "warmup_ms", "mean_ms", "p50_ms", "p95_ms",
            "unanswerable_with_hits", "unanswerable_without_hits",
            "unanswerable_abstention_rate",
        )
        results = [
            {field: result.get(field) for field in fields}
            for result in report["results"]
        ]
        return {
            "dataset": report["dataset"],
            "benchmark": benchmark,
            "k": report["k"],
            "results": results,
        }
    except (KeyError, TypeError, ValueError):
        raise HTTPException(422, "Invalid demo evaluation report") from None


