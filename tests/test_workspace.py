"""Tests for the document workspace API using a temporary database."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag.api import app
from rag.store import Store, load_manifest


DATA = Path(__file__).resolve().parents[1] / "data" / "demo_documents.json"
ADMIN = {"x-api-key": "alpha-admin"}
ANALYST = {"x-api-key": "alpha-analyst"}
OTHER = {"x-api-key": "beta-admin"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    path = tmp_path / "workspace.db"
    load_manifest(Store(path), DATA)
    monkeypatch.setenv("RAG_DB", str(path))
    monkeypatch.setenv("RAG_API_KEYS", '{"alpha-admin":{"tenant":"demo-a","role":"admin"},"alpha-analyst":{"tenant":"demo-a","role":"analyst"},"beta-admin":{"tenant":"demo-b","role":"admin"}}')
    monkeypatch.setenv("RAG_USE_LLM", "0")
    monkeypatch.setenv("RAG_EMBED_MODEL", "hash")
    monkeypatch.delenv("RAG_RERANKER", raising=False)
    with TestClient(app) as test_client:
        yield test_client


def upload_body(access="admin"):
    return {
        "filename": "notes.txt", "title": "Internal notes",
        "regulator": "Example company", "issued": "2025-01-01",
        "access": access, "blocks": [{"id": "b0", "text": "ORCHID-PRIVATE-783"}],
    }


def test_session_requires_key(client):
    assert client.get("/workspace/session").status_code == 401
    result = client.get("/workspace/session", headers=ADMIN).json()
    assert result["tenant"] == "demo-a"
    assert result["role"] == "admin"
    assert result["can_upload"] is True


def test_non_admin_cannot_upload(client):
    assert client.post("/workspace/documents", headers=ANALYST, json=upload_body()).status_code == 403
    assert client.post("/workspace/preview", headers=ANALYST, files={"file": ("notes.txt", b"text")}).status_code == 403


@pytest.mark.parametrize("filename,content,kind", [
    ("notes.txt", b"First paragraph\n\nSecond paragraph", "text"),
    ("figures.csv", b"Category,Value\nTier A,40\nTier B,65", "table"),
])
def test_preview(client, filename, content, kind):
    response = client.post("/workspace/preview", headers=ADMIN, files={"file": (filename, content)})
    assert response.status_code == 200
    assert response.json()["blocks"][0]["kind"] == kind
    assert all(not item["id"].startswith("UPLOAD-") for item in client.get("/workspace/documents", headers=ADMIN).json())


def test_invalid_file(client):
    response = client.post("/workspace/preview", headers=ADMIN, files={"file": ("bad.exe", b"invalid")})
    assert response.status_code == 422


def test_private_upload_and_duplicate(client):
    payload = upload_body()
    first = client.post("/workspace/documents", headers=ADMIN, json=payload)
    second = client.post("/workspace/documents", headers=ADMIN, json=payload)
    assert first.status_code == 200
    assert first.json()["status"] == "inserted"
    assert second.json()["status"] == "unchanged"
    document_id = first.json()["id"]
    for headers in (ANALYST, OTHER):
        rows = client.get("/workspace/documents", headers=headers).json()
        assert document_id not in {row["id"] for row in rows}
        result = client.post("/query", headers=headers, json={"question": "ORCHID-PRIVATE-783"}).json()
        assert "ORCHID-PRIVATE-783" not in str(result)
    result = client.post("/query", headers=ADMIN, json={"question": "ORCHID-PRIVATE-783"}).json()
    assert "ORCHID-PRIVATE-783" in str(result)


def test_shared_upload_and_deletion(client):
    document_id = client.post("/workspace/documents", headers=ADMIN, json=upload_body("all")).json()["id"]
    assert document_id in {row["id"] for row in client.get("/workspace/documents", headers=ANALYST).json()}
    assert client.delete(f"/workspace/documents/{document_id}", headers=OTHER).status_code == 404
    assert client.delete(f"/workspace/documents/{document_id}", headers=ANALYST).status_code == 403
    assert client.delete(f"/workspace/documents/{document_id}", headers=ADMIN).json() == {"deleted": 1}
    assert document_id not in {row["id"] for row in client.get("/workspace/documents", headers=ADMIN).json()}


def test_fixture_versions_are_protected(client):
    records = client.get("/workspace/documents", headers=ADMIN).json()
    statuses = {record["id"]: record["status"] for record in records}
    assert statuses["PAY-01"] == "Superseded"
    assert statuses["PAY-02"] == "Current"
    assert client.delete("/workspace/documents/PAY-02", headers=ADMIN).status_code == 404


def test_evaluation_aggregate_only(client, tmp_path, monkeypatch):
    from eval.run import run
    from rag import workspace

    questions = json.loads(DATA.with_name("demo_questions.json").read_text(encoding="utf-8"))
    store = Store(tmp_path / "evaluation.db")
    load_manifest(store, DATA)
    result = run(store, questions, {"mode": "hybrid", "strategy": "structure", "model": "hash"})
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({
        "dataset": "fictional smoke fixture; not held-out", "k": 5, "results": [result],
    }), encoding="utf-8")
    monkeypatch.setattr(workspace, "REPORT_PATH", report_path)

    response = client.get("/workspace/evaluation", headers=ANALYST)
    assert response.status_code == 200
    assert response.json()["dataset"] == "fictional smoke fixture; not held-out"
    assert all("queries" not in result for result in response.json()["results"])
