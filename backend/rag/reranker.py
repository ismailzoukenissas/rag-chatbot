import re
from typing import List

from langchain_core.documents import Document
from langchain_ollama import ChatOllama

from backend.app.config import settings


def _format_candidates(docs: List[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "?")
        page = d.metadata.get("page", "?")
        text = d.page_content.strip().replace("\n", " ")
        if len(text) > 450:
            text = text[:450] + "..."
        blocks.append(f"[{i}] (source={src}, page={page}) {text}")
    return "\n".join(blocks)


def rerank(query: str, docs: List[Document], top_n: int = 4) -> List[Document]:
    if not docs:
        return []

    top_n = min(top_n, len(docs))

    llm = ChatOllama(
        model=settings.CHAT_MODEL,
        temperature=0.0
    )

    candidates = _format_candidates(docs)

    prompt = f"""
Tu es un reranker. Tu dois choisir les {top_n} meilleurs extraits qui aident à répondre à la QUESTION.
Retourne uniquement une liste d'indices, séparés par des virgules. Exemple: 2,5,7,9

QUESTION: {query}

EXTRAITS:
{candidates}

INDICES:
""".strip()

    response = llm.invoke(prompt)
    out = response.content.strip()

    nums = [int(x) for x in re.findall(r"\d+", out)]

    seen = set()
    picked = []
    for n in nums:
        if 1 <= n <= len(docs) and n not in seen:
            seen.add(n)
            picked.append(n)
        if len(picked) >= top_n:
            break

    if len(picked) < top_n:
        for i in range(1, len(docs) + 1):
            if i not in seen:
                picked.append(i)
            if len(picked) >= top_n:
                break

    return [docs[i - 1] for i in picked]
