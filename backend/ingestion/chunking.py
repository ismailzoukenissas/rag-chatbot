import hashlib
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.config import settings


def _make_chunk_id(source: str, page: int, content: str) -> str:
    """
    Génère un ID stable (utile pour éviter doublons + citations)
    """
    raw = f"{source}|{page}|{content}".encode("utf-8", errors="ignore")
    return hashlib.sha1(raw).hexdigest()[:16]


def split_documents(docs: List[Document], chunk_size: int | None = None, chunk_overlap: int | None = None) -> List[Document]:
    """
    Découpe des documents en chunks et ajoute chunk_id + chunk_index.
    chunk_size / chunk_overlap : par défaut ceux du .env (paramètres utilisés par eval/retrieval_eval.py).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks = splitter.split_documents(docs)

    # Ajout métadonnées pro
    for i, ch in enumerate(chunks):
        src = ch.metadata.get("source", "unknown")
        page = int(ch.metadata.get("page", -1)) if ch.metadata.get("page") is not None else -1

        ch.metadata["chunk_index"] = i
        ch.metadata["chunk_id"] = _make_chunk_id(src, page, ch.page_content[:800])

    return chunks
