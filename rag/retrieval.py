"""Document chunking, hybrid retrieval and relevance ranking."""

import hashlib
import math
import re
from collections import Counter, OrderedDict
from functools import lru_cache
from threading import Lock

EMBEDDING_CACHE_SIZE = 4096

embedding_cache = OrderedDict()
cache_lock = Lock()


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def chunks(rows, strategy="structure", size=80, overlap=15):
    if strategy not in {"fixed", "structure", "parent_child", "contextual"}:
        raise ValueError("Unknown chunk strategy")
    if size <= overlap or overlap < 0:
        raise ValueError("Invalid chunk size or overlap")

    sections = {}
    for row in rows:
        key = (row["doc_id"], row["section"])
        sections.setdefault(key, []).append(row)

    output = []
    for row in rows:
        words = row["text"].split()
        if strategy in {"fixed", "parent_child"} and row["kind"] != "table":
            pieces = [" ".join(words[start:start + size])
                      for start in range(0, len(words), size - overlap)]
        else:
            pieces = [row["text"]]

        evidence_id = f"{row['doc_id']}:{row['id']}"
        # Expand only within sections already filtered by document permissions.
        parent = [row]
        if strategy == "parent_child":
            parent = sections[(row["doc_id"], row["section"])]

        prefix = ""
        if strategy == "contextual":
            prefix = f"{row['title']} | {row['section']} | {row['regulator']} | "

        for index, piece in enumerate(pieces):
            output.append({
                "id": f"{evidence_id}:{index}",
                "evidence": evidence_id,
                "search": prefix + piece,
                "text": piece,
                "row": row,
                "parent": parent,
            })
    return output


def bm25(query, texts, k1=1.5, b=0.75):
    documents = [Counter(tokens(text)) for text in texts]
    document_count = len(documents)
    if not document_count:
        return []

    lengths = [sum(document.values()) for document in documents]
    average_length = sum(lengths) / document_count or 1
    terms = sorted(set(tokens(query)))
    frequencies = {term: sum(term in doc for doc in documents) for term in terms}

    scores = []
    for document, length in zip(documents, lengths):
        score = 0.0
        for term in terms:
            frequency = document[term]
            if not frequency:
                continue
            document_frequency = frequencies[term]
            idf = math.log(1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5))
            denominator = frequency + k1 * (1 - b + b * length / average_length)
            score += idf * frequency * (k1 + 1) / denominator
        scores.append(score)
    return scores


def hashed_vector(text):
    # Deterministic lexical features for local tests, not semantic embeddings.
    vector = Counter()
    for term in tokens(text):
        term_hash = int.from_bytes(hashlib.blake2b(term.encode(), digest_size=8).digest(), "big")
        vector[term_hash % 1024] += 1 if term_hash & 2048 else -1
    norm = math.sqrt(sum(value * value for value in vector.values())) or 1
    return {key: value / norm for key, value in vector.items()}


@lru_cache(maxsize=2)
def neural_model(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


@lru_cache(maxsize=2)
def cross_encoder(name):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name)


def embedding_key(model, text):
    return model, hashlib.sha256(text.encode("utf-8")).hexdigest()


def clear_embedding_cache():
    with cache_lock:
        embedding_cache.clear()


def document_embeddings(texts, model):
    import numpy as np

    if not texts:
        raise ValueError("Document texts cannot be empty")

    keys = [embedding_key(model, text) for text in texts]
    vectors = {}
    missing = {}

    with cache_lock:
        for key, text in zip(keys, texts):
            if key in embedding_cache:
                vectors[key] = embedding_cache[key]
                embedding_cache.move_to_end(key)
            else:
                missing[key] = text

    # Encode only new or changed document content.
    if missing:
        new_vectors = neural_model(model).encode(
            list(missing.values()), normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        with cache_lock:
            for key, vector in zip(missing, new_vectors):
                vector = vector.copy()
                vectors[key] = vector
                embedding_cache[key] = vector
                embedding_cache.move_to_end(key)
            while len(embedding_cache) > EMBEDDING_CACHE_SIZE:
                embedding_cache.popitem(last=False)

    return np.stack([vectors[key] for key in keys])


def dense_scores(query, texts, model="hash"):
    if not texts:
        return []
    if model == "hash":
        query_vector = hashed_vector(query)
        return [
            sum(query_vector.get(key, 0) * value for key, value in hashed_vector(text).items())
            for text in texts
        ]

    query_vector = neural_model(model).encode(
        [query], normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    )[0]
    return (document_embeddings(texts, model) @ query_vector).tolist()


def rrf(rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for position, index in enumerate(dict.fromkeys(ranking), 1):
            scores[index] += 1 / (k + position)
    return sorted(scores, key=lambda index: (-scores[index], index))


def rank(scores, limit):
    positive = (index for index, score in enumerate(scores) if score > 0)
    return sorted(positive, key=lambda index: (-scores[index], index))[:limit]


def rerank_candidates(question, texts, order, model):
    pairs = [(question, texts[index]) for index in order]
    scores = cross_encoder(model).predict(pairs, show_progress_bar=False)
    ranked = [(index, float(score)) for index, score in zip(order, scores)
              if math.isfinite(float(score))]
    return sorted(ranked, key=lambda item: -item[1])


def retrieve(
    rows, question, *, mode="hybrid", strategy="structure", model="hash",
    reranker=None, min_reranker_score=None, k=5, vector_ranker=None,
):
    if mode not in {"dense", "bm25", "hybrid"} or k < 1:
        raise ValueError("Invalid retrieval configuration")
    if min_reranker_score is not None:
        if not reranker:
            raise ValueError("A reranker is required for relevance filtering")
        if not math.isfinite(min_reranker_score):
            raise ValueError("Invalid relevance threshold")

    candidates = chunks(rows, strategy)
    texts = [candidate["search"] for candidate in candidates]
    if not texts:
        return []

    limit = max(50, k)
    rankings = []
    if mode in {"dense", "hybrid"}:
        if vector_ranker is None or model == "hash":
            rankings.append(rank(dense_scores(question, texts, model), limit))
        else:
            rankings.append(vector_ranker(question, candidates, model, strategy, limit))
    if mode in {"bm25", "hybrid"}:
        rankings.append(rank(bm25(question, texts), limit))

    order = rrf(rankings)[:limit]
    relevance_scores = {}
    if reranker and order:
        ranked = rerank_candidates(question, texts, order, reranker)
        relevance_scores = dict(ranked)
        order = [index for index, score in ranked
                 if min_reranker_score is None or score >= min_reranker_score]

    # Return unique source blocks rather than overlapping chunks.
    seen = set()
    results = []
    for index in order:
        candidate = candidates[index]
        evidence_id = candidate["evidence"]
        if evidence_id in seen:
            continue
        if index in relevance_scores:
            candidate["reranker_score"] = relevance_scores[index]
        results.append(candidate)
        seen.add(evidence_id)
        if len(results) == k:
            break
    return results


