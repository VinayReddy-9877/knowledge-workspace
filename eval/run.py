"""Evaluate retrieval quality and query latency using labeled source blocks."""

import argparse
import json
import math
import os
import statistics
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from uuid import uuid4

from rag.retrieval import retrieve
from rag.store import PostgresStore, Store, load_manifest

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MANIFEST = "data/demo_documents.json"


def metrics(ranked, gold, k):
    if not gold:
        return None

    gold = set(gold)
    ranked = list(dict.fromkeys(ranked))[:k]
    recall = len(set(ranked) & gold) / len(gold)
    mrr = next(
        (1 / position for position, source in enumerate(ranked, 1)
         if source in gold),
        0,
    )
    dcg = sum(
        1 / math.log2(position + 1)
        for position, source in enumerate(ranked, 1)
        if source in gold
    )
    ideal_dcg = sum(
        1 / math.log2(position + 1)
        for position in range(1, min(k, len(gold)) + 1)
    )
    return {"recall": recall, "mrr": mrr, "ndcg": dcg / ideal_dcg}


def retrieve_question(store, question, config, k):
    scope = {
        "tenant": question.get("tenant", "demo-a"),
        "role": "analyst",
        "as_of": question["as_of"],
        "regulator": question.get("regulator"),
    }
    visible = store.visible(**scope)
    options = dict(config)
    if isinstance(store, PostgresStore):
        options["vector_ranker"] = partial(store.vector_rank, **scope)

    return retrieve(visible, question["question"], k=k, **options)


def measure(store, question, config, k):
    start = time.perf_counter()
    hits = retrieve_question(store, question, config, k)
    elapsed = (time.perf_counter() - start) * 1000
    ranked = [hit["evidence"] for hit in hits]

    return {
        "id": question["id"],
        "category": question["category"],
        "ranked": ranked,
        "metrics": metrics(ranked, question["gold"], k),
        "ms": elapsed,
    }


def summarize(rows, config, warmup_ms, repeats=1):
    answerable = [row for row in rows if row["metrics"] is not None]
    unanswerable = [row for row in rows if row["metrics"] is None]
    table_questions = [row for row in answerable if row["category"] == "table"]
    multi_hop_questions = [row for row in answerable if row["category"] == "multi_hop"]

    def mean(group, key):
        if not group:
            return None
        return statistics.mean(row["metrics"][key] for row in group)

    with_hits = sum(bool(row["ranked"]) for row in unanswerable)
    without_hits = len(unanswerable) - with_hits
    times = sorted(row["ms"] for row in rows)
    p95_index = math.ceil(0.95 * len(times)) - 1

    return {
        "config": config,
        "total_questions": len(rows) // repeats,
        "answerable": len(answerable) // repeats,
        "unanswerable": len(unanswerable) // repeats,
        "recall_at_k": mean(answerable, "recall"),
        "mrr_at_k": mean(answerable, "mrr"),
        "ndcg_at_k": mean(answerable, "ndcg"),
        "table_recall": mean(table_questions, "recall"),
        "multi_hop_recall": mean(multi_hop_questions, "recall"),
        "unanswerable_with_hits": with_hits,
        "unanswerable_without_hits": without_hits,
        "unanswerable_trials": len(unanswerable),
        "unanswerable_abstention_rate": (
            without_hits / len(unanswerable) if unanswerable else None
        ),
        "warmup_ms": warmup_ms,
        "mean_ms": statistics.mean(times),
        "p50_ms": statistics.median(times),
        "p95_ms": times[p95_index],
        "repeats": repeats,
        "latency_samples": len(times),
        "queries": rows,
    }


def run(store, questions, config, k=5):
    if not questions:
        raise ValueError("Evaluation questions cannot be empty")

    start = time.perf_counter()
    retrieve_question(store, questions[0], config, k)
    warmup_ms = (time.perf_counter() - start) * 1000
    rows = [measure(store, question, config, k) for question in questions]
    return summarize(rows, config, warmup_ms)


def retrieval_configs(model, reranker=None):
    configs = [
        {"mode": "dense", "strategy": "fixed"},
        {"mode": "bm25", "strategy": "fixed"},
        {"mode": "hybrid", "strategy": "fixed"},
        {"mode": "hybrid", "strategy": "structure"},
        {"mode": "hybrid", "strategy": "parent_child"},
        {"mode": "hybrid", "strategy": "contextual"},
    ]
    if reranker:
        configs.extend([
            {"mode": "hybrid", "strategy": "structure", "reranker": reranker},
            {"mode": "hybrid", "strategy": "contextual", "reranker": reranker},
        ])
    return [{**config, "model": model} for config in configs]


@contextmanager
def benchmark_postgres(dsn):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    # Use a fresh schema so demo IDs cannot collide with live workspace data.
    schema = "rag_eval_" + uuid4().hex
    identifier = sql.Identifier(schema)
    with psycopg.connect(dsn, connect_timeout=5) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))

    try:
        benchmark_dsn = make_conninfo(dsn, options=f"-c search_path={schema},public")
        store = PostgresStore(benchmark_dsn)
        with store.connect() as db:
            current = db.execute("SELECT current_schema() AS name").fetchone()
            if current["name"] != schema:
                raise RuntimeError("Benchmark schema is not active")
        load_manifest(store, MANIFEST)
        yield store
    finally:
        with psycopg.connect(dsn, connect_timeout=5) as db:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))


def compare_backends(sqlite, postgres, questions, config, repeats, k=5):
    if not questions or repeats < 1:
        raise ValueError("Questions and at least one repeat are required")

    stores = {"sqlite_numpy": sqlite, "postgresql_pgvector": postgres}
    warmup = {}
    rows = {name: [] for name in stores}
    matching = 0

    # Warm every question scope before timing persistent or cached retrieval.
    for name, store in stores.items():
        start = time.perf_counter()
        for question in questions:
            retrieve_question(store, question, config, k)
        warmup[name] = (time.perf_counter() - start) * 1000

    for repeat in range(repeats):
        for index, question in enumerate(questions):
            order = list(stores)
            if (repeat + index) % 2:
                order.reverse()

            pair = {}
            for name in order:
                row = measure(stores[name], question, config, k)
                row["repeat"] = repeat + 1
                rows[name].append(row)
                pair[name] = row["ranked"]
            matching += pair["sqlite_numpy"] == pair["postgresql_pgvector"]

    results = []
    for name in stores:
        result = summarize(rows[name], config, warmup[name], repeats)
        result["backend"] = name
        results.append(result)

    comparison = {
        "config": config,
        "matching_rankings": matching,
        "paired_queries": len(questions) * repeats,
        "ranking_match_rate": matching / (len(questions) * repeats),
    }
    return results, comparison


def print_results(results):
    for result in results:
        config = result["config"]
        name = f"{config['mode']} / {config['strategy']}"
        if config.get("reranker"):
            name += " / reranked"
        if result.get("backend"):
            name += f" / {result['backend']}"

        print(f"\n{name}")
        print(
            f"Recall@5: {result['recall_at_k']:.3f} | "
            f"MRR@5: {result['mrr_at_k']:.3f} | "
            f"nDCG@5: {result['ndcg_at_k']:.3f}"
        )
        print(
            f"Mean: {result['mean_ms']:.2f} ms | "
            f"P50: {result['p50_ms']:.2f} ms | "
            f"P95: {result['p95_ms']:.2f} ms"
        )
        print(
            "Unanswerable trials with hits: "
            f"{result['unanswerable_with_hits']}/{result['unanswerable_trials']}"
        )
        print(f"Warm-up: {result['warmup_ms']:.2f} ms")
        print(f"Timed queries: {result['latency_samples']}")


def run_regulatory(args):
    """Evaluate the historical source collection locally, without LLM calls."""
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    dsn = os.getenv("RAG_POSTGRES_DSN", "").strip()
    if not dsn or args.model != MODEL:
        raise ValueError("Set RAG_POSTGRES_DSN and use the supported MiniLM model")

    tenant = "regulatory-research"
    folder = Path("data/regulatory")
    documents = json.loads((folder / "documents.json").read_text(encoding="utf-8"))
    questions = json.loads((folder / "regulatory_questions.json").read_text(encoding="utf-8"))
    if not documents or not questions or any(d["tenant"] != tenant for d in documents):
        raise ValueError("Expected a nonempty regulatory research archive and question set")

    # Do not infer effective dates or full supersession from circular publication dates.
    for doc in documents:
        if doc.get("supersedes") is not None:
            raise ValueError("Archive version links require separate verification")
        status = {"RBI-2021-DPSC": "Withdrawn", "RBI-2024-PSO": "Repealed"}.get(doc["id"], "Archival source")
        doc["title"] = f"[{status}; not current guidance] {doc['title']}"

    store = PostgresStore(dsn)
    with store.connect() as db:
        existing = {row["id"] for row in db.execute(
            "SELECT id FROM documents WHERE tenant=%s", (tenant,))}
    if existing - {doc["id"] for doc in documents}:
        raise ValueError("The regulatory tenant contains documents outside this benchmark")

    statuses = [store.ingest(doc) for doc in documents]
    print(f"Archive: {len(documents)} documents | {sum(len(d['blocks']) for d in documents)} blocks")
    print(f"Inserted: {statuses.count('inserted')} | Updated: {statuses.count('updated')} | Unchanged: {statuses.count('unchanged')}", flush=True)

    for question in questions:
        question["tenant"] = tenant
        visible = store.visible(tenant, "analyst", question["as_of"], question.get("regulator"))
        available = {f"{row['doc_id']}:{row['id']}" for row in visible}
        if not set(question["gold"]).issubset(available):
            raise ValueError(f"Gold evidence outside query scope: {question['id']}")

    # Index the full archive once before timing; subsequent queries reuse vectors.
    scope = {"tenant": tenant, "role": "analyst",
             "as_of": max(d["issued"] for d in documents)}
    start = time.perf_counter()
    retrieve(store.visible(**scope), "cybersecurity requirements", mode="dense",
             strategy="contextual", model=args.model,
             vector_ranker=partial(store.vector_rank, **scope))
    preparation_ms = (time.perf_counter() - start) * 1000
    with store.connect() as db:
        count = db.execute("""SELECT COUNT(*) AS total FROM chunk_embeddings
                            WHERE tenant=%s AND model=%s AND strategy='contextual'""",
                           (tenant, args.model)).fetchone()["total"]
    print(f"Persistent contextual embeddings: {count}", flush=True)

    configs = [{"mode": mode, "strategy": "contextual", "model": args.model}
               for mode in ("bm25", "dense", "hybrid")]
    if args.reranker:
        configs.append({**configs[-1], "reranker": args.reranker})

    results = []
    for config in configs:
        print(f"Evaluating {config['mode']}" + (" / reranked" if config.get("reranker") else ""), flush=True)
        result = run(store, questions, config)
        result["backend"] = "postgresql_pgvector" if config["mode"] != "bm25" else "postgresql_bm25"
        results.append(result)
    report = {
        "dataset": "historical regulatory extraction; development labels; not held-out",
        "method": "Selected supporting blocks from extracted text, not exhaustive relevance judgments; no table accuracy or answer correctness evaluation; no external LLM calls.",
        "tenant": tenant, "documents": len(documents), "embeddings": count,
        "preparation_ms": preparation_ms, "k": 5, "results": results,
    }
    path = Path(args.output or folder / "retrieval_results.json")
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_results(results)
    print(f"\nResults saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Compare document retrieval configurations")
    parser.add_argument("--model", default="hash")
    parser.add_argument("--reranker")
    parser.add_argument("--output")
    parser.add_argument("--min-recall", type=float, default=None)
    parser.add_argument("--compare-backends", action="store_true")
    parser.add_argument("--regulatory", action="store_true",
                        help="Index and evaluate the local regulatory archive")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if args.regulatory:
        if args.compare_backends or args.min_recall is not None:
            parser.error("Use --regulatory separately from smoke and backend comparison options")
        run_regulatory(args)
        return

    questions = json.loads(Path("data/demo_questions.json").read_text(encoding="utf-8"))
    if not questions:
        parser.error("Evaluation questions cannot be empty")
    if args.compare_backends:
        if args.model != MODEL:
            parser.error(f"Backend comparison requires --model {MODEL}")
        if args.min_recall is not None:
            parser.error("--min-recall is for the original smoke evaluation")
        if args.repeats < 1:
            parser.error("--repeats must be positive")
        dsn = os.getenv("RAG_POSTGRES_DSN")
        if not dsn:
            parser.error("Set RAG_POSTGRES_DSN before comparing backends")

    comparisons = []
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder) / "index.db")
        load_manifest(store, MANIFEST)
        if args.compare_backends:
            configs = [
                {"mode": "dense", "strategy": "contextual", "model": args.model},
                {"mode": "hybrid", "strategy": "contextual", "model": args.model},
            ]
            if args.reranker:
                configs.append({**configs[-1], "reranker": args.reranker})

            results = []
            with benchmark_postgres(dsn) as postgres:
                for config in configs:
                    print(f"Comparing {config['mode']} / {config['strategy']}"
                          + (" / reranked" if config.get("reranker") else ""), flush=True)
                    pair, comparison = compare_backends(
                        store, postgres, questions, config, args.repeats
                    )
                    results.extend(pair)
                    comparisons.append(comparison)
        else:
            configs = retrieval_configs(args.model, args.reranker)
            results = [run(store, questions, config) for config in configs]

    report = {"dataset": "fictional smoke fixture; not held-out", "k": 5, "results": results}
    if args.compare_backends:
        report["comparison"] = comparisons
        report["method"] = (
            "Full question warm-up per backend and configuration; paired, alternating "
            "query order; latency includes scope filtering and database connections. "
            "Warm-up includes model/cache/index setup and is not an isolated indexing metric."
        )

    default_output = "eval/postgres_results.json" if args.compare_backends else "eval/smoke_results.json"
    output_path = Path(args.output or default_output)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nEmbedding model: {args.model}")
    print(f"Evaluation questions: {len(questions)}")
    print(f"Retrieval configurations: {len(configs)}")
    print_results(results)
    for comparison in comparisons:
        config = comparison["config"]
        name = config["mode"] + (" / reranked" if config.get("reranker") else "")
        print(f"Ranking agreement ({name}): "
              f"{comparison['matching_rankings']}/{comparison['paired_queries']}")
    print(f"\nResults saved to {output_path}")

    if args.min_recall is not None:
        baseline = next(
            result for result in results
            if result["config"]["mode"] == "hybrid"
            and result["config"]["strategy"] == "structure"
            and not result["config"].get("reranker")
        )
        if baseline["recall_at_k"] < args.min_recall:
            raise SystemExit("Smoke recall regression")


if __name__ == "__main__":
    main()
