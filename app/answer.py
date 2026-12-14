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


# Words too common to prove that a source supports a claim.
STOPWORDS = set(
    "a an and are as at be been both but by can could did do does for from had has have how i if in into is it "
    "its may more most no not of on one only or other should so some such than that the their them then there "
    "these they this those to used using was were what when where which while who why will with would yes you "
    "according answer document documents mentioned page provided source sources stated".split()
)
NUMBER_WORDS = {w: float(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def key_numbers(text: str) -> set[float]:
    """Standalone numbers: '1,223' -> 1223.0, '91.40%' -> 91.4. Skips names like 'B1'."""
    found = re.findall(r"(?<![\w.,-])\d[\d,]*(?:\.\d+)?(?!\w)", text)
    return {float(n.replace(",", "")) for n in found}


def key_terms(text: str) -> set[str]:
    words = re.findall(r"[^\W_]+(?:[-'’][^\W_]+)*", text.lower())
    return {w for w in words if len(w) > 1 and not w[0].isdigit() and w not in STOPWORDS}


def has_term(term: str, text: str) -> bool:
    """Match on the start of the word, so 'images' also finds 'image'."""
    stem = term[:max(4, len(term) - 3)]
    pattern = r"[-\s]?".join(re.escape(part) for part in stem.split("-"))
    return re.search(r"(?<![^\W_])" + pattern, text.lower()) is not None


def text_supports(claim: str, question: str, text: str) -> bool:
    """Every number, and enough of the words the answer adds (SUPPORT_MIN_OVERLAP), must be in the text."""
    numbers = key_numbers(claim)
    text_numbers = key_numbers(text) | {NUMBER_WORDS[w] for w in re.findall(r"\w+", text.lower()) if w in NUMBER_WORDS}
    if not numbers <= text_numbers:
        return False
    terms = key_terms(claim)
    # Words repeated from the question prove nothing, unless the claim has nothing else.
    new = {t for t in terms if not has_term(t, question)}
    terms = new or (set() if numbers else terms)
    return not terms or sum(has_term(t, text) for t in terms) / len(terms) >= config.SUPPORT_MIN_OVERLAP


def citations_supported(answer: str, question: str, chunks: list[dict]) -> bool:
    """Check each sentence against the chunks it cites. This is word matching, not
    understanding: it catches citations to unrelated text, not subtle errors.
    Call it only after check_citations has confirmed the source numbers."""
    all_cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    if not all_cited:  # the refusal text makes no claim
        return True
    text = re.sub(r"\([^()\n]*, page \d+\)", " ", answer)                # source label copied from the prompt
    text = re.sub(r"(?m)^\s*\d+[.)]\s+", "", text)                       # list numbering
    if not re.search(r"\w", re.sub(r"\[\d+\]", "", text)):               # citations but no answer
        return False
    text = re.sub(r"([.!?])\s*((?:\[\d+\][\s,]*)+)", r" \2\1 ", text)      # "fact. [1]" -> "fact [1]."
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", sentence)} or all_cited
        claim = re.sub(r"\[\d+\]", " ", sentence)
        if not text_supports(claim, question, "\n".join(chunks[n - 1]["content"] for n in sorted(cited))):
            return False
    return True


def ask(question: str, k: int = config.TOP_K) -> dict:
    query_vec = llm.embed([question], is_query=True)[0]
    with db.connect() as conn:
        chunks = db.vector_search(conn, query_vec, k)
    if not chunks:
        return {"answer": NOT_FOUND, "sources": []}

    prompt = f"Sources:\n{build_context(chunks)}\n\nQuestion: {question}"
    answer = llm.chat(SYSTEM, prompt)
    ok, cited = check_citations(answer, len(chunks))
    ok = ok and citations_supported(answer, question, chunks)
    if not ok:  # one retry with a sharper reminder, then refuse
        answer = llm.chat(SYSTEM, prompt + "\n\nRemember: cite sources like [1], and only a source whose text "
                                           "states the answer, or give the exact refusal text.")
        ok, cited = check_citations(answer, len(chunks))
        ok = ok and citations_supported(answer, question, chunks)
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
