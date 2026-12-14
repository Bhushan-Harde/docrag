"""Load every PDF in a folder into Postgres.

Usage:  python -m app.ingest data/docs
"""
import sys
import time
from pathlib import Path

from app import config, db, llm
from app.chunker import chunk_document
from app.pdf_loader import load_pdf

BATCH = 32  # embed 32 chunks per request instead of one at a time


def ingest_file(conn, path: Path) -> int:
    pages = load_pdf(path)
    chunks = chunk_document(pages, config.CHUNK_WORDS, config.CHUNK_OVERLAP)
    if not chunks:
        print(f"  skipped {path.name}: no extractable text (scanned PDF?)")
        return 0
    vectors = []
    for i in range(0, len(chunks), BATCH):
        vectors += llm.embed([c["content"] for c in chunks[i:i + BATCH]])
    db.replace_document(conn, path.name, chunks, vectors)
    return len(chunks)


def main(folder: str) -> None:
    files = sorted(Path(folder).glob("*.pdf"))
    if not files:
        sys.exit(f"No PDFs found in {folder}")
    start = time.time()
    total = 0
    with db.connect() as conn:
        for f in files:
            n = ingest_file(conn, f)
            print(f"  {f.name}: {n} chunks")
            total += n
    print(f"Done: {len(files)} files, {total} chunks in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/docs")
