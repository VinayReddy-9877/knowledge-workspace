"""Extract PDF drafts and load reviewed document manifests."""

import argparse
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from rag.store import PostgresStore, Store, load_manifest


@lru_cache(maxsize=1)
def pdf_converter():
    from docling.document_converter import DocumentConverter

    return DocumentConverter()


def parse_pdf(path):
    result = pdf_converter().convert(str(path))
    status = getattr(result.status, "value", str(result.status))
    if status != "success":
        raise ValueError(f"Incomplete PDF conversion: {status}")

    document = result.document
    blocks = []
    section = ""

    for index, (item, _) in enumerate(document.iterate_items()):
        label = str(getattr(item, "label", "")).lower()
        if "table" in label:
            text = item.export_to_markdown(doc=document)
            kind = "table"
        else:
            text = getattr(item, "text", "")
            kind = "text"

        if not text or not text.strip():
            continue
        if "section_header" in label or label.endswith("title"):
            section = text

        provenance = getattr(item, "prov", [])
        page = provenance[0].page_no if provenance else None
        blocks.append({
            "id": f"b{index}", "page": page, "section": section,
            "kind": kind, "text": text,
        })

    return blocks


def pdf_draft(metadata, path):
    if not path.is_file():
        raise FileNotFoundError(path)
    content = path.read_bytes()
    if not content.startswith(b"%PDF-"):
        raise ValueError(f"Not a PDF: {path}")

    blocks = parse_pdf(path)
    if not blocks:
        raise ValueError(f"No content extracted: {path}")

    # Keep tables intact; split long paragraphs before contextual retrieval.
    output = []
    for block in blocks:
        words = block["text"].split()
        if block["kind"] == "text" and len(words) > 100:
            for start in range(0, len(words), 85):
                output.append({**block, "id": f"{block['id']}-{start}",
                               "text": " ".join(words[start:start + 100])})
        else:
            output.append(block)

    document = {key: value for key, value in metadata.items() if key != "pdf"}
    document["pdf_sha256"] = hashlib.sha256(content).hexdigest()
    document["blocks"] = output
    tables = sum(block["kind"] == "table" for block in output)
    missing_pages = sum(block["page"] is None for block in output)
    print(f"{document['id']}: {len(output)} blocks | {tables} tables | "
          f"{missing_pages} without page provenance", flush=True)
    return document


def prepare_drafts(manifest, draft, pdf=None, pdf_dir=None):
    metadata = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if pdf:
        if not isinstance(metadata, dict):
            raise ValueError("Single PDF metadata must be a JSON object")
        documents = [pdf_draft(metadata, Path(pdf))]
    else:
        if not isinstance(metadata, list) or not metadata:
            raise ValueError("PDF catalog must be a nonempty JSON list")
        paths = [Path(pdf_dir) / entry["pdf"] for entry in metadata]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing PDFs: " + ", ".join(missing))
        documents = [pdf_draft(entry, path) for entry, path in zip(metadata, paths)]

    output = Path(draft)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(documents, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Draft saved: {output} ({len(documents)} documents)")
    print("Review extraction, page references, tables and version links before ingestion.")


def main():
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("--db", default=os.getenv("RAG_DB", "data/index.db"))
    parser.add_argument("--storage", choices=("sqlite", "postgresql"),
                        default=os.getenv("RAG_STORAGE", "sqlite"))
    pdf_options = parser.add_mutually_exclusive_group()
    pdf_options.add_argument("--pdf", help="Extract a single PDF using metadata from a JSON object")
    pdf_options.add_argument("--pdf-dir", help="Extract a catalog of local PDFs")
    parser.add_argument("--draft", help="Write a draft manifest without indexing")
    args = parser.parse_args()

    if args.pdf or args.pdf_dir:
        if not args.draft:
            parser.error("PDF extraction requires --draft")
        prepare_drafts(args.manifest, args.draft, pdf=args.pdf, pdf_dir=args.pdf_dir)
        return

    if args.draft:
        parser.error("--draft requires --pdf or --pdf-dir")

    if args.storage == "postgresql":
        dsn = os.getenv("RAG_POSTGRES_DSN", "").strip()
        if not dsn:
            parser.error("RAG_POSTGRES_DSN is required for PostgreSQL")
        store = PostgresStore(dsn)
    elif args.storage == "sqlite":
        store = Store(args.db)
    else:
        parser.error("Invalid storage backend")

    statuses = load_manifest(store, args.manifest)
    print(f"Documents: {len(statuses)} | inserted: {statuses.count('inserted')} | "
          f"updated: {statuses.count('updated')} | unchanged: {statuses.count('unchanged')}")


if __name__ == "__main__":
    main()
