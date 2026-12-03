"""Recherche lexicale BM25 (Okapi) sur les chunks de documents.db, sans dépendance externe.

Complète la recherche vectorielle : elle retrouve les termes exacts (« CASE WHEN », « ROLLUP »,
« 6/20 ») que les embeddings rapprochent mal. Le filtre de rôle est appliqué AVANT le classement :
un chunk interdit n'est jamais noté (FR-03).
"""
import math
import os
import re
import unicodedata
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from backend.config import settings

K1, B = 1.5, 0.75

STOPWORDS = set("""
a au aux avec ce ces cet cette d dans de des du elle en est et etre il ils je l la le les leur lui
ma mais me meme mes moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sont sur
ta te tes toi ton tu un une vos votre vous y c s n quel quelle quels quelles quoi comment est-ce
fait faire peut il-y-a ya entre plus tres the of to and is in what how
""".split())


def tokenize(text: str) -> List[str]:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [t for t in re.findall(r"[a-z0-9_]+(?:/[0-9]+)?", text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


class BM25Index:
    def __init__(self, docs: Sequence[Document]):
        self.docs = list(docs)
        self.tfs = [Counter(tokenize(d.page_content)) for d in self.docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int, doc_roles: Optional[Sequence[str]] = None) -> List[Tuple[Document, float]]:
        """(chunk, score) triés par score décroissant ; score 0 exclu. doc_roles=None : pas de filtre."""
        terms = tokenize(query)
        allowed = None if doc_roles is None else set(doc_roles)
        scored = []
        for doc, tf, length in zip(self.docs, self.tfs, self.lens):
            if allowed is not None and doc.metadata.get("role") not in allowed:
                continue  # filtre DANS la recherche
            s = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (K1 + 1) / (f + K1 * (1 - B + B * length / self.avg))
            if s > 0:
                scored.append((doc, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


_cache: Dict[str, object] = {"index": None, "key": None}


def _index() -> BM25Index:
    """Index construit depuis documents.db, reconstruit quand la base change."""
    from backend.storage import document_store

    path = settings.DOCUMENTS_DB
    key = (path, os.path.getmtime(path) if os.path.exists(path) else None)
    if _cache["index"] is None or _cache["key"] != key:
        _cache.update(index=BM25Index(document_store.all_chunks()), key=key)
    return _cache["index"]


def search(query: str, k: int, doc_roles: Optional[Sequence[str]] = None) -> List[Tuple[Document, float]]:
    return _index().search(query, k, doc_roles)
