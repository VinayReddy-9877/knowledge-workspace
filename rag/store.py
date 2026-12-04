"""Document storage with version links and access filters."""

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    tenant TEXT NOT NULL,
    id TEXT NOT NULL,
    title TEXT NOT NULL,
    regulator TEXT NOT NULL,
    issued TEXT NOT NULL,
    role TEXT NOT NULL,
    supersedes TEXT,
    source TEXT NOT NULL,
    hash TEXT NOT NULL,
    PRIMARY KEY (tenant, id),
    FOREIGN KEY (tenant, supersedes) REFERENCES documents(tenant, id)
);
CREATE TABLE IF NOT EXISTS blocks (
    tenant TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    id TEXT NOT NULL,
    page INTEGER,
    section TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (tenant, doc_id, id),
    FOREIGN KEY (tenant, doc_id) REFERENCES documents(tenant, id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS doc_scope ON documents(tenant, role, issued);
CREATE INDEX IF NOT EXISTS version_links ON documents(tenant, supersedes);
"""


def digest(value):
    content = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode()).hexdigest()


class Store:
    def __init__(self, path):
        self.path = path
        with self.connect() as db:
            self.create_schema(db)

    def create_schema(self, db):
        for statement in SCHEMA.strip().split(";"):
            if statement.strip():
                db.execute(statement)

    def sql(self, statement):
        return statement

    def execute(self, db, statement, args=()):
        return db.execute(self.sql(statement), args)

    def begin_write(self, db, tenant):
        db.execute("BEGIN IMMEDIATE")

    def insert_blocks(self, db, blocks):
        statement = self.sql("INSERT INTO blocks VALUES (?, ?, ?, ?, ?, ?, ?)")
        cursor = db.cursor()
        try:
            cursor.executemany(statement, blocks)
        finally:
            cursor.close()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db
        finally:
            db.close()

    def ingest(self, doc):
        required = ("tenant", "id", "title", "regulator", "issued", "role", "source", "blocks")
        if any(not doc.get(key) for key in required):
            raise ValueError("Missing document metadata or blocks")
        date.fromisoformat(doc["issued"])
        if ":" in doc["id"] or any(":" in block["id"] for block in doc["blocks"]):
            raise ValueError("IDs cannot contain colons")
        if len({block["id"] for block in doc["blocks"]}) != len(doc["blocks"]):
            raise ValueError("Duplicate block IDs")
        if any(not block["text"].strip() for block in doc["blocks"]):
            raise ValueError("Empty block")

        content_hash = digest(doc)
        tenant = doc["tenant"]
        document_id = doc["id"]
        parent = doc.get("supersedes")

        # Update the document and its blocks in one transaction.
        with self.connect() as db:
            self.begin_write(db, tenant)
            old = self.execute(
                db,
                "SELECT * FROM documents WHERE tenant=? AND id=?", (tenant, document_id)
            ).fetchone()
            if old and old["hash"] == content_hash:
                return "unchanged"

            if old:
                version_fields = ("issued", "role", "supersedes", "regulator")
                if any(old[field] != doc.get(field) for field in version_fields):
                    raise ValueError("Version metadata is immutable; ingest a new version instead")

            if parent:
                predecessor = self.execute(
                    db,
                    "SELECT * FROM documents WHERE tenant=? AND id=?", (tenant, parent)
                ).fetchone()
                if (not predecessor or predecessor["issued"] >= doc["issued"]
                        or predecessor["role"] != doc["role"]
                        or predecessor["regulator"] != doc["regulator"]):
                    raise ValueError("Invalid full-supersession link")
                sibling = self.execute(
                    db,
                    "SELECT id FROM documents WHERE tenant=? AND supersedes=? AND id<>?",
                    (tenant, parent, document_id),
                ).fetchone()
                if sibling:
                    raise ValueError("Ambiguous full-supersession branch")

            self.execute(db, """
                INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant, id) DO UPDATE SET
                    title=excluded.title, source=excluded.source, hash=excluded.hash
            """, (tenant, document_id, doc["title"], doc["regulator"], doc["issued"],
                  doc["role"], parent, doc["source"], content_hash))

            self.execute(db, "DELETE FROM blocks WHERE tenant=? AND doc_id=?", (tenant, document_id))
            blocks = [
                (tenant, document_id, block["id"], block.get("page"),
                 block.get("section", ""), block.get("kind", "text"), block["text"])
                for block in doc["blocks"]
            ]
            self.insert_blocks(db, blocks)

        return "updated" if old else "inserted"

    def delete(self, tenant, document_id):
        # Reject deletion of a successor, which would silently revive its predecessor.
        # Foreign keys also protect predecessors that still have a successor.
        with self.connect() as db:
            self.begin_write(db, tenant)
            row = self.execute(
                db,
                "SELECT supersedes FROM documents WHERE tenant=? AND id=?", (tenant, document_id)
            ).fetchone()
            if row and row["supersedes"]:
                raise ValueError("Version-chain deletion requires an explicit retention policy")
            return self.execute(
                db,
                "DELETE FROM documents WHERE tenant=? AND id=?", (tenant, document_id)
            ).rowcount

    def visible(self, tenant, role, as_of=None, regulator=None, historical=False):
        with self.connect() as db:
            return self.visible_rows(db, tenant, role, as_of, regulator, historical)

    def visible_rows(self, db, tenant, role, as_of=None, regulator=None, historical=False):
        as_of = as_of or date.today().isoformat()
        date.fromisoformat(as_of)
        sql = """
            SELECT b.*, d.title, d.regulator, d.issued, d.source, d.supersedes, d.hash
            FROM blocks b
            JOIN documents d ON b.tenant=d.tenant AND b.doc_id=d.id
            WHERE d.tenant=? AND d.role IN ('all', ?) AND d.issued<=?
        """
        args = [tenant, role, as_of]
        if regulator:
            sql += " AND d.regulator=?"
            args.append(regulator)
        if not historical:
            sql += """ AND NOT EXISTS (
                SELECT 1 FROM documents n
                WHERE n.tenant=d.tenant AND n.supersedes=d.id AND n.issued<=?
            )"""
            args.append(as_of)
        sql += " ORDER BY d.id, b.page NULLS FIRST, b.id"

        return [dict(row) for row in self.execute(db, sql, args)]


class PostgresStore(Store):
    @contextmanager
    def connect(self):
        import psycopg
        from psycopg.rows import dict_row

        with psycopg.connect(
            self.path, row_factory=dict_row, connect_timeout=5
        ) as db:
            yield db

    def create_schema(self, db):
        db.execute("SELECT pg_advisory_xact_lock(hashtext('workspace.schema'), 0)")
        super().create_schema(db)
        db.execute("""
            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                tenant TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                block_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                model TEXT NOT NULL,
                strategy TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                embedding vector(384) NOT NULL,
                PRIMARY KEY (tenant, model, strategy, chunk_id),
                FOREIGN KEY (tenant, doc_id, block_id)
                    REFERENCES blocks(tenant, doc_id, id) ON DELETE CASCADE
            )
        """)
        db.execute("""
            CREATE INDEX IF NOT EXISTS embedding_block
            ON chunk_embeddings(tenant, doc_id, block_id)
        """)

    def sql(self, statement):
        return statement.replace("?", "%s")

    def begin_write(self, db, tenant):
        # Serialize writes within a tenant so version checks cannot race.
        db.execute(
            "SELECT pg_advisory_xact_lock(hashtext('workspace.tenant'), hashtext(%s))",
            (tenant,),
        )


    def vector_rank(self, question, candidates, model, strategy, limit, *,
                    tenant, role, as_of=None, regulator=None, historical=False):
        import numpy as np
        from pgvector.psycopg import register_vector
        from rag.retrieval import chunks, document_embeddings, embedding_key, neural_model

        if not candidates:
            return []

        if model != "sentence-transformers/all-MiniLM-L6-v2":
            raise ValueError("Persistent vectors currently support MiniLM-L6-v2")

        with self.connect() as db:
            self.begin_write(db, tenant)
            register_vector(db)

            # Recheck the authorized snapshot before indexing or searching.
            rows = self.visible_rows(db, tenant, role, as_of, regulator, historical)
            if candidates != chunks(rows, strategy):
                raise ValueError("Document scope changed; retry the query")

            chunk_ids = [chunk["id"] for chunk in candidates]
            hashes = {
                chunk["id"]: embedding_key(model, chunk["search"])[1]
                for chunk in candidates
            }
            stored = db.execute("""
                SELECT chunk_id, content_hash FROM chunk_embeddings
                WHERE tenant=%s AND model=%s AND strategy=%s
                    AND chunk_id=ANY(%s)
            """, (tenant, model, strategy, chunk_ids)).fetchall()
            existing = {row["chunk_id"]: row["content_hash"] for row in stored}
            missing = [chunk for chunk in candidates
                       if existing.get(chunk["id"]) != hashes[chunk["id"]]]

            # Persist only missing or changed embeddings.
            if missing:
                vectors = document_embeddings([chunk["search"] for chunk in missing], model)
                if vectors.shape != (len(missing), 384) or not np.isfinite(vectors).all():
                    raise ValueError("Invalid document embeddings")
                if np.any(np.linalg.norm(vectors, axis=1) == 0):
                    raise ValueError("Zero document embedding")
                with db.cursor() as cursor:
                    cursor.executemany("""
                        INSERT INTO chunk_embeddings
                            (tenant, doc_id, block_id, chunk_id, model, strategy,
                             content_hash, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (tenant, model, strategy, chunk_id) DO UPDATE SET
                            content_hash=excluded.content_hash, embedding=excluded.embedding
                    """, [
                        (tenant, chunk["row"]["doc_id"], chunk["row"]["id"],
                         chunk["id"], model, strategy, hashes[chunk["id"]], vector)
                        for chunk, vector in zip(missing, vectors)
                    ])

            query_vector = neural_model(model).encode(
                [question], normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )[0]
            if (query_vector.shape != (384,) or not np.isfinite(query_vector).all()
                    or np.linalg.norm(query_vector) == 0):
                raise ValueError("Invalid query embedding")

            # Search only the chunks in the authorized snapshot.
            ranked = db.execute("""
                SELECT e.chunk_id, e.embedding <=> %s AS distance
                FROM chunk_embeddings e
                JOIN unnest(%s::text[]) WITH ORDINALITY AS requested(id, position)
                    ON e.chunk_id=requested.id
                WHERE e.tenant=%s AND e.model=%s AND e.strategy=%s
                ORDER BY distance, requested.position
                LIMIT %s
            """, (query_vector, chunk_ids, tenant, model, strategy, limit)).fetchall()

        positions = {chunk_id: index for index, chunk_id in enumerate(chunk_ids)}
        return [positions[row["chunk_id"]] for row in ranked if row["distance"] < 1]


def load_manifest(store, path):
    documents = json.loads(Path(path).read_text(encoding="utf-8"))
    return [store.ingest(document) for document in documents]


