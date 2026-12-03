"""Reranking par LLM (listwise) : le LLM relit les RETRIEVAL_K candidats de la recherche et choisit,
dans l'ordre, les FINAL_K plus utiles pour répondre. Activé par RERANK_ENABLED=true.

Il donne un ORDRE, pas un score : l'abstention (FLOOR) reste décidée par la similarité cosinus
(décision D4, docs/00_audit.md).
"""
import re
from typing import List

from langchain_core.documents import Document

from backend.llm.client import complete
from backend.llm.prompts import RERANK_PROMPT
from backend.rag.citations import label


def _format_candidates(docs: List[Document]) -> str:
    blocks = []
    for i, d in enumerate(docs, start=1):
        text = d.page_content.strip().replace("\n", " ")
        if len(text) > 450:
            text = text[:450] + "..."
        blocks.append(f"[{i}] {label(d)} {text}")  # [cours.pdf p.3] / [talk.mp3 12:30], comme les citations
    return "\n".join(blocks)


def rerank(query: str, docs: List[Document], top_n: int = 4) -> List[Document]:
    if not docs:
        return []
    top_n = min(top_n, len(docs))

    out = complete(
        RERANK_PROMPT.format(top_n=top_n, query=query, candidates=_format_candidates(docs)),
        temperature=0.0,
        max_tokens=40,  # la réponse n'est qu'une liste d'indices : plus court = plus rapide
    )

    picked: List[int] = []
    for n in (int(x) for x in re.findall(r"\d+", out)):
        if 1 <= n <= len(docs) and n not in picked:
            picked.append(n)
        if len(picked) >= top_n:
            break

    # compléter avec l'ordre d'origine si le LLM a renvoyé trop peu d'indices
    for i in range(1, len(docs) + 1):
        if len(picked) >= top_n:
            break
        if i not in picked:
            picked.append(i)

    return [docs[i - 1] for i in picked]
