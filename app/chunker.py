"""Split page text into overlapping word windows.

Chunks never cross a page boundary, so every chunk has exactly one page number
and citations can point to the right page.
"""


def chunk_page(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + size]
        chunks.append(" ".join(window))
        if start + size >= len(words):   # last window already reached the end
            break
    return chunks


def chunk_document(pages: list[dict], size: int, overlap: int) -> list[dict]:
    """pages: output of load_pdf. Returns [{"page", "chunk_index", "content"}]."""
    out = []
    for p in pages:
        for piece in chunk_page(p["text"], size, overlap):
            out.append({"page": p["page"], "chunk_index": len(out), "content": piece})
    return out
