from typing import List, Dict, Any
from langchain_core.documents import Document


def format_sources(docs: List[Document], max_snippet: int = 220) -> List[Dict[str, Any]]:
    """
    Retourne une liste de citations propres (source, page, chunk_id, snippet).
    + Déduplique (source,page,chunk_id).
    """
    sources = []
    seen = set()

    for d in docs:
        src = d.metadata.get("source", "?")
        page = d.metadata.get("page")  # None pour .txt/.md/.docx
        chunk_id = d.metadata.get("chunk_id", "?")

        key = (src, page, chunk_id)
        if key in seen:
            continue
        seen.add(key)

        text = " ".join(d.page_content.split())
        snippet = text[:max_snippet] + ("..." if len(text) > max_snippet else "")

        sources.append({
            "source": src,
            "page": page,
            "chunk_id": chunk_id,
            "snippet": snippet,
        })

    return sources
