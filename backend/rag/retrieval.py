"""Recherche des informations utiles à une question : vecteurs, graphe ou hybride."""
from dataclasses import dataclass, field
from typing import List, Optional

from langchain_core.documents import Document

from backend.config import RETRIEVAL_MODES, settings
from backend.indexing import graph_index, vector_index
from backend.storage import document_store


@dataclass
class RetrievalResult:
    mode: str
    docs: List[Document] = field(default_factory=list)   # chunks de texte
    facts: List[str] = field(default_factory=list)       # relations issues du graphe
    entities: List[str] = field(default_factory=list)    # entités reconnues dans la question


def _vector(query: str, k: int) -> List[Document]:
    return vector_index.similarity_search(query, k)


def _graph(query: str, k: int, use_llm: bool = True) -> RetrievalResult:
    found = graph_index.query_graph(query, use_llm=use_llm)
    docs = document_store.get_chunks(found["chunk_ids"][:k])
    return RetrievalResult("graph", docs, found["facts"], found["entities"])


def _merge(*lists: List[Document]) -> List[Document]:
    """Fusionne plusieurs listes en alternant (round-robin) et en supprimant les doublons."""
    merged, seen = [], set()
    for i in range(max((len(l) for l in lists), default=0)):
        for l in lists:
            if i < len(l):
                cid = l[i].metadata.get("chunk_id") or l[i].page_content[:80]
                if cid not in seen:
                    seen.add(cid)
                    merged.append(l[i])
    return merged


def retrieve(query: str, mode: Optional[str] = None, k: Optional[int] = None) -> RetrievalResult:
    mode = mode or settings.RETRIEVAL_MODE
    k = k or settings.RETRIEVAL_K
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Mode inconnu '{mode}'. Choix possibles : {', '.join(RETRIEVAL_MODES)}")

    if mode == "vector":
        return RetrievalResult("vector", _vector(query, k))

    if mode == "graph":
        return _graph(query, k)

    # hybride : les deux représentations, fusionnées.
    # Pas d'appel LLM pour trouver les entités : les vecteurs couvrent déjà la question.
    g = _graph(query, k, use_llm=False)
    docs = _merge(_vector(query, k), g.docs)[:k]
    return RetrievalResult("hybrid", docs, g.facts, g.entities)
