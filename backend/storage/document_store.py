"""Stockage brut des chunks (texte + métadonnées) dans SQLite.

C'est la source de vérité : l'index vectoriel et le graphe ne sont que des
représentations construites à partir de ces chunks, et y renvoient par chunk_id.
"""
import json
import sqlite3
from typing import Dict, Iterable, List

from langchain_core.documents import Document

from backend.config import settings


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(settings.DOCUMENTS_DB)
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            page INTEGER,
            chunk_index INTEGER,
            content TEXT NOT NULL,
            metadata TEXT NOT NULL
        )
        """
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
    return con


def save_chunks(chunks: Iterable[Document], reset: bool = False) -> int:
    rows = [
        (
            d.metadata["chunk_id"],
            d.metadata.get("source", "unknown"),
            d.metadata.get("page"),
            d.metadata.get("chunk_index"),
            d.page_content,
            json.dumps(d.metadata, ensure_ascii=False, default=str),
        )
        for d in chunks
    ]
    with _connect() as con:
        if reset:
            con.execute("DELETE FROM chunks")
        con.executemany("INSERT OR REPLACE INTO chunks VALUES (?, ?, ?, ?, ?, ?)", rows)
    return len(rows)


def _row_to_document(row) -> Document:
    content, metadata = row
    return Document(page_content=content, metadata=json.loads(metadata))


def get_chunk(chunk_id: str) -> Document | None:
    with _connect() as con:
        row = con.execute(
            "SELECT content, metadata FROM chunks WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
    return _row_to_document(row) if row else None


def get_chunks(chunk_ids: List[str]) -> List[Document]:
    """Renvoie les chunks dans l'ordre des chunk_ids demandés."""
    if not chunk_ids:
        return []
    placeholders = ",".join("?" * len(chunk_ids))
    with _connect() as con:
        rows = con.execute(
            f"SELECT chunk_id, content, metadata FROM chunks WHERE chunk_id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
    by_id: Dict[str, Document] = {cid: _row_to_document((c, m)) for cid, c, m in rows}
    return [by_id[cid] for cid in chunk_ids if cid in by_id]


def all_chunks() -> List[Document]:
    with _connect() as con:
        rows = con.execute("SELECT content, metadata FROM chunks ORDER BY chunk_index").fetchall()
    return [_row_to_document(r) for r in rows]


def stats() -> Dict[str, int]:
    with _connect() as con:
        chunks, sources = con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT source) FROM chunks"
        ).fetchone()
    return {"chunks": chunks, "sources": sources}
