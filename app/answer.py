"""Answer a question from the stored documents, with checked citations.

Usage:  python -m app.answer "What is the minimum attendance required?"
"""
import re
import sys

from app import config, db, llm

NOT_FOUND = "I couldn't find this in the documents."

SYSTEM = f"""You answer questions using ONLY the numbered sources given to you.
Rules:
- Every sentence with a fact must end with its source number in brackets, like [2].
- Use only source numbers that appear in the list.
- If the sources do not contain the answer, reply exactly: {NOT_FOUND}
- Do not use outside knowledge. Keep the answer short."""


def build_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({c['doc_name']}, page {c['page']})\n{c['content']}"
        for i, c in enumerate(chunks, start=1)
    )


def check_citations(answer: str, n_sources: int) -> tuple[bool, set[int]]:
    """Valid if the answer is the refusal text, or cites at least one source
    and every cited number is between 1 and n_sources."""
    if answer.strip() == NOT_FOUND:
        return True, set()
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    ok = bool(cited) and all(1 <= n <= n_sources for n in cited)
    return ok, cited


def ask(question: str, k: int = config.TOP_K) -> dict:
    query_vec = llm.embed([question], is_query=True)[0]
    with db.connect() as conn:
        chunks = db.vector_search(conn, query_vec, k)
    if not chunks:
        return {"answer": NOT_FOUND, "sources": []}

    prompt = f"Sources:\n{build_context(chunks)}\n\nQuestion: {question}"
    answer = llm.chat(SYSTEM, prompt)
    ok, cited = check_citations(answer, len(chunks))
    if not ok:  # one retry with a sharper reminder, then refuse
        answer = llm.chat(SYSTEM, prompt + "\n\nRemember: cite sources like [1], or give the exact refusal text.")
        ok, cited = check_citations(answer, len(chunks))
    if not ok:
        return {"answer": NOT_FOUND, "sources": [], "note": "answer withheld: citations failed check"}

    sources = [
        {"n": i, "doc_name": c["doc_name"], "page": c["page"]}
        for i, c in enumerate(chunks, start=1) if i in cited
    ]
    return {"answer": answer, "sources": sources}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or input("Question: ")
    result = ask(q)
    print("\n" + result["answer"] + "\n")
    for s in result["sources"]:
        print(f"  [{s['n']}] {s['doc_name']}, page {s['page']}")
    if "note" in result:
        print(f"  ({result['note']})")
