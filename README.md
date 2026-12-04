# Knowledge Workspace

**Author:** K VINAY REDDY

A multi-tenant document search and question-answering application for researching policies, internal documents and historical regulatory publications. Users retrieve evidence within their assigned tenant and role, inspect source passages and compare document versions. Admins can preview documents before indexing them.

The application uses FastAPI, Streamlit, PostgreSQL with pgvector, Sentence Transformers and optional Gemini generation. SQLite and a deterministic hash encoder provide a lightweight local baseline.

## System architecture

```mermaid
flowchart TD
    U["Streamlit workspace"] --> API["FastAPI"]
    API --> AUTH["API key: resolve tenant and role"]

    subgraph INGEST["Document ingestion"]
        FILES["PDF, TXT, CSV or JSON manifest"] --> PARSE["Docling for PDF / text and CSV parsers"]
        PARSE --> REVIEW["Review blocks, tables and page metadata"]
        REVIEW --> WRITE["Validate and ingest documents"]
    end
    AUTH -->|"Admin upload"| FILES
    WRITE --> DB[("Document store: PostgreSQL or SQLite")]

    subgraph RETRIEVE["Authorized retrieval"]
        SCOPE["Filter by tenant, role, date and regulator"] --> CHUNK["Chunk authorized blocks"]
        CHUNK --> BM["BM25 keyword ranking"]
        CHUNK --> EMB["MiniLM embeddings / reuse cached vectors"]
        EMB --> VEC["Exact cosine similarity: pgvector or NumPy"]
        BM --> FUSION["Reciprocal rank fusion"]
        VEC --> FUSION
        FUSION --> RANK["Optional cross-encoder reranking"]
        RANK --> EVIDENCE["Top-k unique source blocks and metadata"]
    end
    AUTH -->|"Search question"| SCOPE
    DB --> SCOPE
    EMB <-->|"Persist or reuse document vectors"| PG[("pgvector embeddings")]

    subgraph ANSWER["Answer generation"]
        EVIDENCE --> MODE{"LLM enabled and permitted?"}
        MODE -->|"No"| ONLY["Evidence only / insufficient evidence"]
        MODE -->|"Yes"| GEN["Gemini: generate cited claims"]
        GEN --> CHECK{"Citation IDs valid?"}
        CHECK -->|"No or provider failure"| ONLY
        CHECK -->|"Yes"| VERIFY{"Optional LLM claim review"}
        VERIFY -->|"Passed or disabled"| RESULT["Cited answer: unverified_answer"]
        VERIFY -->|"Rejected or unavailable"| ONLY
    end
    RESULT --> OUT["Answer, sources and retrieval metrics"]
    ONLY --> OUT
    OUT --> U
```

The diagram shows the hybrid retrieval path. BM25-only and dense-only modes are also available. JSON manifests can be ingested directly; the PDF review step is used for extracted drafts. The CLI supports local ingestion without a workspace login.

- **Document processing:** Docling extracts text, tables and page references from PDFs. Content hashes prevent unchanged documents from being inserted again.
- **Retrieval:** Fixed, structure, parent-child and contextual chunking are available. Contextual chunks add document title, section and regulator metadata. Access filters run before ranking. MiniLM produces 384-dimensional embeddings; PostgreSQL persists missing or changed vectors during retrieval, while SQLite supports in-process similarity scoring. A deterministic hash encoder is available for lightweight baseline tests.
- **Answer generation:** Gemini receives authorized evidence only. Citation IDs are validated, and an optional second request checks support for each claim and returns source quotations. Failed generation or verification returns evidence rather than unsupported claims. The historical archive is restricted to evidence-only retrieval.
- **Evaluation:** `eval/run.py` measures retrieval against labeled source blocks and saves results. The Streamlit evaluation page compares the saved synthetic reports separately from the active chat configuration.

## Application screenshots

Screenshots from the local Streamlit workspace using fictional demo documents.

### Workspace login

![Workspace login](screenshots/Login.png)

### Document search interface

![Document search interface](screenshots/Interface.png)

### Retrieved evidence and response

Evidence-only mode showing retrieved source blocks and query timings.

![Retrieved evidence and response](screenshots/Response.png)

### Document upload

![Document upload](screenshots/Upload.png)

## Tech stack

| Component | Technology |
| --- | --- |
| Language and numerical computing | Python, NumPy |
| Document extraction | Docling, RapidOCR |
| Embeddings and ranking | Sentence Transformers, MiniLM, BM25, RRF, cross-encoder |
| Storage | PostgreSQL, pgvector, SQLite, Psycopg |
| Generation | Google Gemini, Google GenAI SDK |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Pandas |
| Testing and packaging | Pytest, Docker |

## Retrieval experiments

Two development datasets were used. Neither is an independent held-out benchmark.

| Dataset | Documents | Questions |
| --- | ---: | ---: |
| Fictional fixtures | 11 | 24 |
| Historical RBI and SEBI archive | 6 | 30 |

The historical collection contains 2,227 extracted blocks and 174 table blocks, all with page references. Docling extracted the PDFs locally. The archive benchmark stored 2,227 contextual embeddings in PostgreSQL.

### Historical archive results

| Method | Recall@5 | MRR@5 | nDCG@5 | p95 retrieval (ms) |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.692 | 0.628 | 0.645 | 299.10 |
| Dense | 0.750 | 0.663 | 0.681 | 439.31 |
| Hybrid | 0.827 | 0.658 | 0.697 | 580.04 |
| Hybrid + reranking | 0.808 | 0.712 | 0.737 | 3,546.93 |

Hybrid retrieval improved recall by 13.5 percentage points over BM25. Reranking improved the order of retrieved evidence but increased latency and slightly reduced recall. Hybrid retrieval without reranking is the recommended default for the archive.

The benchmark contains 26 answerable questions and four unanswerable questions. Each configuration returned evidence for two unanswerable questions. Retrieval hits alone do not measure answer correctness or abstention. Gold labels identify selected supporting blocks rather than every relevant passage. Table extraction accuracy and real-document answer accuracy remain unverified.

### Synthetic experiments and tests

- Reranked hybrid retrieval reached Recall@5 and nDCG@5 of 1.00 on the fictional development fixture.
- A paired NumPy/pgvector benchmark recorded 432 timed requests and identical rankings in all 216 comparisons. PostgreSQL was slower on this small fixture; persistent storage is its main benefit here.
- 65 regression tests passed locally. Tests cover retrieval, document lifecycle, access filtering, workspace operations and mocked generation/claim verification.
- Four live Gemini checks on fictional data returned the expected results: current version, historical version, table lookup and insufficient evidence. All three generated answers passed the optional LLM review. This small functional check is not an answer-accuracy benchmark.
- Five live PostgreSQL tenant/role checks passed, including positive access for the authorized compliance user and denial of the other tenant's synthetic confidential token. Missing and invalid API keys were also rejected.
- The local CPU Docker image built successfully. In an isolated container, dependency checks, ingestion of 11 demo documents, private-file exclusions, API authentication and evidence retrieval passed. The Streamlit login, search, knowledge base, upload page and evaluation dashboard were checked locally.

Detailed synthetic results are in `eval/`. The paired backend experiment and archive evaluation account for 432 and 120 timed retrieval requests respectively (552 total). Latencies are local measurements, not production service guarantees.

## Run locally

Use Python 3.10 or newer. Run these commands from the project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Only copy the template when creating a new local configuration. Keep real credentials in `.env`, never `.env.example`. Environment variables in the terminal override settings in `.env`.

### SQLite baseline

```powershell
$env:RAG_STORAGE = "sqlite"
$env:RAG_USE_LLM = "0"
python -m pytest -q
python -m rag.ingest data/demo_documents.json
python -m eval.run --min-recall 0.85
```

The application can retrieve evidence without a Gemini key. Ingestion creates a local SQLite database; evaluation uses a separate temporary database. Unchanged documents are not duplicated. The tests use mocked provider responses rather than paid API calls.

### PostgreSQL and semantic retrieval

Docker Desktop must be running for this local database setup. Create the container once:

```powershell
docker run -d --name knowledge-postgres -p 127.0.0.1:5434:5432 -e POSTGRES_DB=knowledge_workspace -e POSTGRES_USER=workspace -e POSTGRES_PASSWORD=workspace_local_dev -v knowledge_pgdata:/var/lib/postgresql/data pgvector/pgvector:pg17
```

If the container already exists, use `docker start knowledge-postgres` instead. These credentials are for local development only. After PostgreSQL is ready, set the following in `.env` (or equivalent terminal variables):

```dotenv
RAG_STORAGE=postgresql
RAG_POSTGRES_DSN=postgresql://workspace:workspace_local_dev@127.0.0.1:5434/knowledge_workspace
RAG_RETRIEVAL_MODE=hybrid
RAG_CHUNK_STRATEGY=contextual
RAG_EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
RAG_RERANKER=
```

Use a fresh terminal if earlier environment overrides are still set. Activate the virtual environment and load the fictional documents:

```powershell
python -m rag.ingest data/demo_documents.json --storage postgresql
```

The first semantic query downloads model weights if they are not cached. The optional reranker is `cross-encoder/ms-marco-MiniLM-L6-v2`.

### Start the application

Backend terminal:

```powershell
python -m uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

In a second terminal, activate the same environment and start the interface:

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Workspace: http://127.0.0.1:8501. API documentation: http://127.0.0.1:8000/docs.

| Local demo key | Tenant | Role |
| --- | --- | --- |
| `admin-demo` | demo-a | admin |
| `analyst-demo` | demo-a | analyst |
| `beta-demo` | demo-b | admin |

Ask how many hours payment operators have to report a critical settlement incident. With the reference date set to January 1, 2026, the expected source is `PAY-02:b1` (6 hours). For June 1, 2024, it is `PAY-01:b1` (12 hours). These values are fictional, not regulatory advice.

### Optional answer generation

Set a valid `GEMINI_API_KEY` in `.env`, set `RAG_USE_LLM=1` and restart the backend. `gemini-3.1-flash-lite` was used for the local live checks; model access depends on the account. Use free quota only if running without a billing budget.

Set `RAG_VERIFY_CLAIMS=1` to enable a second Gemini request for claim review. The response remains `unverified_answer` even when review passes. The review is not independent factual verification. Keep `RAG_FALLBACK_MODEL` blank unless a fallback is needed. Do not send private content to an external provider without authorization.

## Evaluation commands

```powershell
# Hash baseline
python -m eval.run --min-recall 0.85

# Neural retrieval and reranking
python -m eval.run --model sentence-transformers/all-MiniLM-L6-v2 --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --output eval/reranked_results.json

# Paired backend comparison (set RAG_POSTGRES_DSN in the terminal first)
python -m eval.run --compare-backends --model sentence-transformers/all-MiniLM-L6-v2 --reranker cross-encoder/ms-marco-MiniLM-L6-v2 --repeats 3
```

Set `RAG_POSTGRES_DSN` as a terminal environment variable before running the backend comparison or archive evaluation; these benchmark commands do not read `.env` automatically.

The paired benchmark uses separate temporary storage/schema for its fixtures. Re-running benchmarks replaces the specified result files; preserve the recorded measurements if needed.

## Historical regulatory archive

The included demo fixtures are fictional. A separate local research archive uses six actual historical RBI and SEBI documents identified in `data/regulatory_sources.json`. The two RBI publications in this collection are marked withdrawn or repealed. The collection is not a complete or current compliance reference. External generation is disabled for the regulatory-research tenant.

PDF extraction is optional and requires Docling (version 2.155.0 was used locally):

```powershell
python -m pip install docling==2.155.0
python -m rag.ingest data/regulatory_sources.json --pdf-dir data/regulatory/raw --draft data/regulatory/documents.json
```

Download source PDFs from the official source pages only where authorized. Review extracted text, tables, page references and regulatory status before indexing. The large SEBI framework produced an extraction warning about dropped table cells. OCR and table quality need source-level review. Do not treat publication dates as verified effective dates or partial clarifications as full replacements.

For a locally prepared archive and labeled `data/regulatory/regulatory_questions.json`, with PostgreSQL configured:

```powershell
python -m eval.run --regulatory --model sentence-transformers/all-MiniLM-L6-v2 --reranker cross-encoder/ms-marco-MiniLM-L6-v2
```

This benchmark runs retrieval only, without LLM calls. Raw PDFs, extracted text, question labels and detailed archive results stay under the ignored `data/regulatory/` directory. They are not included in the shareable demo. Reproducing the exact archive benchmark requires those local files.

## Local Docker build

The Dockerfile installs CPU-only PyTorch and packages the backend (not Streamlit). From the project root:

```powershell
docker build -t knowledge-workspace:local .
docker run --rm knowledge-workspace:local python -m pip check
```

A local isolated-container smoke test also passed using SQLite and the hash encoder. The image does not contain the local `.env`, regulatory archive or generated database. Optional Docling PDF extraction requires installing Docling separately in the runtime environment. No cloud hosting is needed for local execution.

## Repository layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit workspace |
| `rag/api.py` | Authentication and query endpoint |
| `rag/workspace.py` | Document management and evaluation API |
| `rag/store.py` | SQLite and PostgreSQL storage, access filters and version links |
| `rag/retrieval.py` | Chunking, BM25, embeddings, fusion and reranking |
| `rag/generation.py` | Gemini adapter, citation validation and claim review |
| `rag/ingest.py` | Manifest ingestion and PDF extraction |
| `eval/` | Benchmark runner and synthetic results |
| `data/` | Fictional fixtures and regulatory source catalog |
| `tests/` | Automated regression tests |
| `screenshots/` | Local application screenshots |

## Limitations

This is a local portfolio implementation. API-key authentication and application-level access filtering do not establish production security or database-enforced row-level security. PostgreSQL uses exact vector ranking; large-scale approximate search performance has not been measured. The regulatory archive does not establish current compliance requirements. Previously displayed chat evidence can remain in active sessions after document deletion.

The Docker image and in-process backend smoke test were validated locally with SQLite. PostgreSQL was tested separately on the host. The GitHub Actions workflow is configured; its final remote test result has not been verified. No public deployment or production performance is claimed.
