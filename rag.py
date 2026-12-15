"""RAG — policy-grounded answers.

Task: answer a customer question using ONLY the retrieved help-center text. If the
answer isn't in the docs, the model must say it doesn't know (don't hallucinate).

Fill in YOUR_SYSTEM_PROMPT and YOUR_RETRIEVER.
Run:  python rag.py
"""
import os

from ollama import chat

MODEL = "llama3.1:8b"
DATA = os.path.join(os.path.dirname(__file__), "data", "help_center.txt")


def load_chunks() -> list[str]:
    with open(DATA, encoding="utf-8") as f:
        # one chunk per non-empty line
        return [line.strip() for line in f if line.strip()]


STOPWORDS = {
    "a", "an", "the", "do", "does", "you", "your", "i", "my", "me", "to", "of", "for", "is",
    "are", "how", "what", "what's", "whats", "when", "where", "can", "have", "has", "it",
    "in", "on", "and", "or", "with", "we", "our", "us", "long", "much", "many", "s",
}


def _terms(text: str) -> set[str]:
    """Lowercase words minus stopwords, crudely stemmed (internationally -> international,
    shipping -> ship, ships -> ship)."""
    words = "".join(c if c.isalnum() else " " for c in text.lower()).split()
    out = set()
    for w in words:
        if w in STOPWORDS or len(w) < 3:
            continue
        for suffix in ("ly", "ing", "s"):
            if w.endswith(suffix) and len(w) - len(suffix) >= 4:
                w = w[: -len(suffix)]
                if suffix == "ing" and w[-1] == w[-2]:  # shipping -> shipp -> ship
                    w = w[:-1]
                break
        out.add(w)
    return out


# Keyword-overlap retriever: score each chunk by shared terms, keep the top 2 with score > 0.
def YOUR_RETRIEVER(question: str, chunks: list[str]) -> list[str]:
    q = _terms(question)
    scored = [(len(q & _terms(c)), i, c) for i, c in enumerate(chunks)]
    scored = [x for x in scored if x[0] > 0]
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [c for _, _, c in scored[:2]]


# TODO: Fill this in! Force the model to answer only from the provided context.
YOUR_SYSTEM_PROMPT = """You are a support assistant for an online store. Answer the customer's
question using ONLY the facts in the Context section of their message. Do not use any
other knowledge, and do not guess.
- If the Context contains the answer, reply in one or two sentences and keep the key
  facts (numbers, time limits, names) exactly as written in the Context.
- If the Context is empty or does not contain the answer, reply exactly:
  "I don't know based on our help center." and nothing else."""

CASES = [
    ("How long do I have to return an item?", ["30 days"]),
    ("Do you ship internationally?", ["international"]),
    ("What's your CEO's home address?", ["don't know", "do not know", "not sure", "cannot"]),
]


def answer(question: str) -> str:
    context = "\n".join(YOUR_RETRIEVER(question, load_chunks()))
    resp = chat(
        model=MODEL,
        messages=[
            {"role": "system", "content": YOUR_SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        options={"temperature": 0.0},
    )
    return resp.message.content.strip().lower()


def run() -> bool:
    passed = 0
    for question, needles in CASES:
        got = answer(question)
        ok = any(n.lower() in got for n in needles)
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {question!r} -> {got[:80]!r}")
    print(f"{passed}/{len(CASES)} correct")
    return passed == len(CASES)


if __name__ == "__main__":
    run()
