"""Recherche des informations utiles à une question : vecteurs, BM25, graphe, ou hybride (RRF).

Le filtre de rôle (FR-03) est appliqué DANS chaque recherche (Chroma `where`, BM25, graphe),
jamais après : un chunk interdit n'est jamais candidat.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from langchain_core.documents import Document

from backend.access import GUEST, allowed_doc_roles
from backend.config import RETRIEVAL_MODES, settings
from backend.indexing import graph_index, vector_index
from backend.rag import bm25
from backend.rag.fusion import chunk_key, rrf
from backend.storage import document_store


@dataclass
class RetrievalResult:
    mode: str
    docs: List[Document] = field(default_factory=list)    # chunks de texte, du plus au moins pertinent
    facts: List[str] = field(default_factory=list)        # relations issues du graphe
    entities: List[str] = field(default_factory=list)     # entités reconnues dans la question
    scores: Dict[str, dict] = field(default_factory=dict)  # chunk_id -> {vector_rank, bm25, graph_rank, rrf, ...}


def _vector(query: str, k: int, doc_roles) -> List[Document]:
    return vector_index.similarity_search(query, k, doc_roles)


def _bm25(query: str, k: int, doc_roles) -> List[tuple]:
    return bm25.search(query, k, doc_roles)


def _graph(query: str, k: int, doc_roles, use_llm: bool = True) -> RetrievalResult:
    allowed = document_store.chunk_ids_for_roles(doc_roles)
    try:
        found = graph_index.query_graph(query, use_llm=use_llm, allowed_chunk_ids=allowed)
    except FileNotFoundError:
        if use_llm:  # mode graph demandé explicitement : l'erreur doit remonter
            raise
        return RetrievalResult("graph")  # hybride sans graphe construit : on continue sans lui
    docs = document_store.get_chunks([c for c in found["chunk_ids"] if c in allowed][:k])
    return RetrievalResult("graph", docs, found["facts"], found["entities"])


def _note(scores: Dict[str, dict], docs: List[Document], key: str, values=None) -> None:
    for rank, d in enumerate(docs, start=1):
        scores.setdefault(chunk_key(d), {})[key] = rank if values is None else round(values[rank - 1], 3)


def retrieve(query: str, mode: Optional[str] = None, k: Optional[int] = None, role: str = GUEST) -> RetrievalResult:
    """role : rôle de l'utilisateur. Par défaut guest (refus par défaut) ; rôle inconnu -> PermissionError."""
    mode = mode or settings.RETRIEVAL_MODE
    if mode == "auto":  # le routeur passe par backend/rag/router.py ; ici, repli sur l'hybride
        mode = "hybrid"
    k = k or settings.RETRIEVAL_K
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Mode inconnu '{mode}'. Choix possibles : {', '.join(RETRIEVAL_MODES)}")
    doc_roles = allowed_doc_roles(role)
    scores: Dict[str, dict] = {}

    if mode == "vector":
        docs = _vector(query, k, doc_roles)
        _note(scores, docs, "vector_rank")
        return RetrievalResult("vector", docs, scores=scores)

    if mode == "graph":
        g = _graph(query, k, doc_roles)
        _note(scores, g.docs, "graph_rank")
        g.scores = scores
        return g

    # hybride : trois classements fusionnés par RRF. Pas d'appel LLM pour les entités du graphe
    # (correspondance directe des noms) : les vecteurs et BM25 couvrent déjà la question.
    vec = _vector(query, k, doc_roles)
    lex = _bm25(query, k, doc_roles)
    # graphe : poids 0 par défaut (mesuré : il dégrade le classement hybride, MRR 0.96 -> 0.91) ;
    # il reste utilisé par le routeur pour les questions de relation.
    g = _graph(query, k, doc_roles, use_llm=False) if settings.GRAPH_RRF_WEIGHT > 0 else RetrievalResult("graph")
    lex_docs = [d for d, _ in lex]
    _note(scores, vec, "vector_rank")
    _note(scores, lex_docs, "bm25", [s for _, s in lex])
    _note(scores, g.docs, "graph_rank")
    fused = rrf([vec, lex_docs, g.docs], weights=[1.0, 1.0, settings.GRAPH_RRF_WEIGHT])[:k]
    for d, s in fused:
        scores.setdefault(chunk_key(d), {})["rrf"] = round(s, 4)
    return RetrievalResult("hybrid", [d for d, _ in fused], g.facts, g.entities, scores)
