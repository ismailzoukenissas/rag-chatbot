"""Fusion de classements par Reciprocal Rank Fusion (RRF).

score(chunk) = somme sur chaque classement de 1 / (RRF_K + rang). Un chunk bien placé dans
plusieurs classements (vecteurs, BM25, graphe) remonte, sans avoir à comparer des scores
d'échelles différentes.
"""
from typing import Dict, List, Sequence, Tuple

from langchain_core.documents import Document

RRF_K = 60


def chunk_key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or doc.page_content[:80]


def rrf(rankings: Sequence[Sequence[Document]], k: int = RRF_K,
        weights: Sequence[float] | None = None) -> List[Tuple[Document, float]]:
    """weights : poids de chaque classement (1.0 par défaut). Un poids faible pour le graphe évite
    qu'il noie les vecteurs et BM25 sur les questions qui ne portent pas sur des relations."""
    scores: Dict[str, float] = {}
    docs: Dict[str, Document] = {}
    weights = weights or [1.0] * len(rankings)
    for ranking, w in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            key = chunk_key(doc)
            docs.setdefault(key, doc)
            scores[key] = scores.get(key, 0.0) + w / (k + rank)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [(docs[key], scores[key]) for key in ordered]
