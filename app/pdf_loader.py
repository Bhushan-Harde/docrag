"""Read a PDF and return its text page by page."""
import re
from pathlib import Path

import pymupdf


def clean(text: str) -> str:
    text = text.replace("­", "")          # soft hyphens from PDF line breaks
    text = re.sub(r"-\n(\w)", r"\1", text)     # join words split across lines: "regu-\nlation"
    text = re.sub(r"\s+", " ", text)           # collapse all whitespace to single spaces
    return text.strip()


def load_pdf(path: Path) -> list[dict]:
    """Return [{"page": 1, "text": "..."}, ...], skipping empty pages."""
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = clean(page.get_text())
            if text:
                pages.append({"page": i, "text": text})
    return pages
