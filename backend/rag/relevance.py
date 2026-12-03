"""Score de pertinence question/chunk pour décider de s'abstenir (FR-04, décision D4).

Score = similarité cosinus entre l'embedding de la question et celui du chunk (nomic-embed-text).
Contrairement au rang RRF ou au reranker LLM, c'est un score absolu, comparable d'une question à
l'autre : on peut donc lui appliquer un seuil FLOOR, calibré avec eval/try_floors.py.
"""
from typing import Dict, List, Sequence

import numpy as np
from langchain_core.documents import Document

from backend.indexing import vector_index
from backend.llm.client import get_embeddings


def _cos(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else 0.0


def cosine_scores(question: str, docs: Sequence[Document]) -> List[float]:
    """Similarité cosinus question/chunk, dans l'ordre de docs."""
    if not docs:
        return []
    emb = get_embeddings()
    q = emb.embed_query(question)
    ids = [d.metadata.get("chunk_id") for d in docs]
    stored: Dict[str, list] = vector_index.embeddings_for([i for i in ids if i])
    missing = [i for i, cid in enumerate(ids) if cid not in stored]
    if missing:
        computed = emb.embed_documents([docs[i].page_content for i in missing])
        for i, vec in zip(missing, computed):
            stored[ids[i] or f"_{i}"] = vec
            ids[i] = ids[i] or f"_{i}"
    return [_cos(q, stored[cid]) for cid in ids]
