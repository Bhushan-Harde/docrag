"""Database helpers: save chunks and run vector search."""
import psycopg

from app import config


def to_pgvector(vec: list[float]) -> str:
    """pgvector accepts a text literal like '[0.1,0.2,...]' cast to ::vector."""
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"


def connect():
    return psycopg.connect(config.DATABASE_URL)


def replace_document(conn, doc_name: str, chunks: list[dict], vectors: list[list[float]]) -> None:
    """Delete old chunks of this file, then insert the new ones (safe to re-run)."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE doc_name = %s", (doc_name,))
        cur.executemany(
            """INSERT INTO chunks (doc_name, page, chunk_index, content, embedding)
               VALUES (%s, %s, %s, %s, %s::vector)""",
            [
                (doc_name, c["page"], c["chunk_index"], c["content"], to_pgvector(v))
                for c, v in zip(chunks, vectors)
            ],
        )
    conn.commit()


def vector_search(conn, query_vec: list[float], k: int) -> list[dict]:
    """Return the k chunks closest to the query. <=> is cosine distance (0 = identical)."""
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id, doc_name, page, content, embedding <=> %s::vector AS distance
               FROM chunks
               ORDER BY distance
               LIMIT %s""",
            (to_pgvector(query_vec), k),
        )
        rows = cur.fetchall()
    return [
        {"id": r[0], "doc_name": r[1], "page": r[2], "content": r[3], "distance": float(r[4])}
        for r in rows
    ]
