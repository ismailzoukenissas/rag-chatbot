"""Reranking optionnel : le LLM choisit les extraits les plus pertinents."""
import re
from typing import List

from langchain_core.documents import Document

from backend.llm.client import complete
from backend.llm.prompts import RERANK_PROMPT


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

    out = complete(
        RERANK_PROMPT.format(top_n=top_n, query=query, candidates=_format_candidates(docs)),
        temperature=0.0,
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
