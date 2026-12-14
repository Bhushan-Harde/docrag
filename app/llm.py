"""Thin wrappers around the Ollama HTTP API (embeddings + chat)."""
import requests

from app import config

# nomic-embed-text is trained with these task prefixes; using them improves retrieval.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def embed(texts: list[str], is_query: bool = False) -> list[list[float]]:
    prefix = QUERY_PREFIX if is_query else DOC_PREFIX
    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/embed",
        json={"model": config.EMBED_MODEL, "input": [prefix + t for t in texts]},
        timeout=300,
    )
    resp.raise_for_status()
    vectors = resp.json()["embeddings"]
    if vectors and len(vectors[0]) != config.EMBED_DIM:
        raise ValueError(f"Expected {config.EMBED_DIM}-dim embeddings, got {len(vectors[0])}")
    return vectors


def chat(system: str, user: str) -> str:
    resp = requests.post(
        f"{config.OLLAMA_HOST}/api/chat",
        json={
            "model": config.CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0.1},  # low temperature = fewer made-up details
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()
