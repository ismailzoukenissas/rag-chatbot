from typing import List, Optional

from langchain_core.documents import Document

from backend.app.config import settings
from backend.ingestion.index import load_index


def retrieve(query: str, k: Optional[int] = None) -> List[Document]:
    """
    Retourne les k chunks les plus proches (vector search).
    """
    k = k or settings.RETRIEVAL_K
    db = load_index()
    return db.similarity_search(query, k=k)
