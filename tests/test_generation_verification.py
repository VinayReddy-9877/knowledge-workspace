"""Tests for the optional claim review and local archive boundary."""
import json
from types import SimpleNamespace

import pytest

from rag import generation


@pytest.fixture
def hits():
    return [{"parent": [{
        "tenant": "demo-a", "doc_id": "PAY-02", "id": "b1",
        "title": "Incident policy", "page": 1, "section": "Reporting",
        "text": "Critical incidents must be reported within 6 hours.",
        "source": None, "issued": "2025-01-01", "supersedes": None,
    }]}]


def response(payload):
    return SimpleNamespace(text=json.dumps(payload), usage_metadata=None)


@pytest.fixture
def review_enabled(monkeypatch):
    monkeypatch.setenv("RAG_VERIFY_CLAIMS", "1")
    monkeypatch.setattr(generation, "generate_with_gemini", lambda *args: response({
        "claims": [{"text": "Within 6 hours.", "citations": ["PAY-02:b1"]}],
    }))


def test_supported_claim(hits, review_enabled, monkeypatch):
    def judge(claims, evidence, model):
        assert set(evidence) == {"PAY-02:b1"}
        return response({"decisions": [{"index": 0, "supported": True,
                         "quotes": {"PAY-02:b1": "within 6 hours"}}]})
    monkeypatch.setattr(generation, "verify_with_gemini", judge)
    result = generation.answer("Reporting deadline?", hits, True)
    assert result["verification"]["status"] == "passed"
    assert result["claims"][0]["text"] == "Within 6 hours."
    assert result["status"] == "unverified_answer"


@pytest.mark.parametrize("decision", [
    {"index": 0, "supported": False, "quotes": {}},
    {"index": 0, "supported": True, "quotes": {"PAY-02:b1": "within 12 hours"}},
    {"index": 0, "supported": True, "quotes": {"OTHER:b1": "within 6 hours"}},
    {"index": 1, "supported": True, "quotes": {"PAY-02:b1": "within 6 hours"}},
    {"index": 0, "supported": "true", "quotes": {"PAY-02:b1": "within 6 hours"}},
    {"index": 0, "supported": True, "quotes": {}},
])
def test_rejected_review(hits, review_enabled, monkeypatch, decision):
    monkeypatch.setattr(generation, "verify_with_gemini", lambda *args: response({"decisions": [decision]}))
    result = generation.answer("Reporting deadline?", hits, True)
    assert result["status"] == "insufficient_evidence"
    assert result["claims"] == []
    assert result["verification"]["status"] == "rejected"


def test_wrong_number_rejected_by_judge(hits, review_enabled, monkeypatch):
    monkeypatch.setattr(generation, "generate_with_gemini", lambda *args: response({
        "claims": [{"text": "Within 12 hours.", "citations": ["PAY-02:b1"]}],
    }))
    def judge(claims, evidence, model):
        assert claims[0]["text"] == "Within 12 hours."
        return response({"decisions": [{"index": 0, "supported": False, "quotes": {}}]})
    monkeypatch.setattr(generation, "verify_with_gemini", judge)
    assert generation.answer("Reporting deadline?", hits, True)["claims"] == []


def test_malformed_review(hits, review_enabled, monkeypatch):
    monkeypatch.setattr(generation, "verify_with_gemini", lambda *args: SimpleNamespace(text="not JSON"))
    assert generation.answer("Deadline?", hits, True)["claims"] == []


def test_verifier_unavailable(hits, review_enabled, monkeypatch):
    def unavailable(*args):
        raise generation.GenerationError(429)
    monkeypatch.setattr(generation, "verify_with_gemini", unavailable)
    result = generation.answer("Deadline?", hits, True)
    assert result["status"] == "generation_unavailable"
    assert not result["claims"]


def test_disabled_review(hits, review_enabled, monkeypatch):
    monkeypatch.delenv("RAG_VERIFY_CLAIMS")
    def unexpected(*args):
        pytest.fail("Verifier must not be called when disabled")
    monkeypatch.setattr(generation, "verify_with_gemini", unexpected)
    assert generation.answer("Deadline?", hits, True)["verification"]["status"] == "disabled"


def test_archive_never_sent_to_provider(hits, review_enabled, monkeypatch):
    hits[0]["parent"][0]["tenant"] = "regulatory-research"
    def unexpected(*args):
        pytest.fail("Archive must not be sent to Gemini")
    monkeypatch.setattr(generation, "generate_with_gemini", unexpected)
    monkeypatch.setattr(generation, "verify_with_gemini", unexpected)
    result = generation.answer("Deadline?", hits, True)
    assert result["status"] == "retrieved_evidence_only"
    assert result["claims"] == []
