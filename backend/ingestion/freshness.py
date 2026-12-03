"""Fraîcheur des documents (FR-02) et purge dans les TROIS stockages.

Un document dont la date `reviewed` (data/manifest.csv) a plus de FRESHNESS_DAYS jours est périmé :
ses chunks sont retirés de documents.db, de ChromaDB et du graphe, il devient donc introuvable.
Un document sans date valide est traité comme périmé (refus par défaut).
"""
from datetime import date, datetime
from typing import Dict, Iterable, List, Optional

from backend.config import settings
from backend.indexing import graph_index, vector_index
from backend.storage import document_store


def parse_day(value: Optional[str]) -> Optional[date]:
    try:
        return datetime.strptime(str(value).strip(), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def age_days(reviewed: Optional[str], today: Optional[date] = None) -> Optional[int]:
    day = parse_day(reviewed)
    return None if day is None else ((today or date.today()) - day).days


def is_stale(reviewed: Optional[str], today: Optional[date] = None) -> bool:
    age = age_days(reviewed, today)
    return age is None or age > settings.FRESHNESS_DAYS


def purge_chunks(chunk_ids: Iterable[str]) -> Dict[str, int]:
    ids = set(chunk_ids)
    if not ids:
        return {"documents_db": 0, "chroma": 0, "graph_nodes": 0}
    return {
        "documents_db": document_store.delete_chunks(ids),
        "chroma": vector_index.delete(sorted(ids)),
        "graph_nodes": graph_index.purge_chunks(ids),
    }


def purge_source(source: str) -> Dict[str, int]:
    """Retire un document entier des trois stockages."""
    return purge_chunks(document_store.chunk_ids_by_source().get(source, set()))


def purge_stale(today: Optional[date] = None) -> List[str]:
    """Purge tous les documents stockés devenus périmés. Renvoie les sources purgées."""
    purged = []
    for source, meta in document_store.source_metadata().items():
        if is_stale(meta.get("reviewed"), today):
            result = purge_source(source)
            print(f"🗑️  Périmé (reviewed={meta.get('reviewed') or '?'}) : {source} purgé {result}")
            purged.append(source)
    return purged
