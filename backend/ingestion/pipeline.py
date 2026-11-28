"""Pipeline d'ingestion : documents -> chunks -> stockage -> vecteurs (+ graphe).

Utilisation :
    python -m backend.ingestion.pipeline --reset            # vecteurs seulement
    python -m backend.ingestion.pipeline --reset --graph    # vecteurs + graphe
"""
import argparse
import time
from typing import Dict, List, Optional

from langchain_core.documents import Document

from backend.config import settings
from backend.indexing import graph_index, vector_index
from backend.ingestion.chunking import split_documents
from backend.ingestion.loaders import load_all_documents
from backend.storage import document_store


def _dedupe(chunks: List[Document]) -> List[Document]:
    seen, unique = set(), []
    for c in chunks:
        cid = c.metadata["chunk_id"]
        if cid not in seen:
            seen.add(cid)
            unique.append(c)
    return unique


def run_ingestion(
    data_dir: Optional[str] = None,
    reset: bool = False,
    vectors: bool = True,
    graph: bool = False,
) -> Dict[str, object]:
    t0 = time.time()
    data_dir = data_dir or settings.DATA_DIR

    # 1. Ingestion : chargement + découpage
    docs = load_all_documents(data_dir)
    if not docs:
        raise ValueError(f"Aucun document supporté trouvé dans {data_dir}")
    chunks = _dedupe(split_documents(docs))
    print(f"✂️  {len(docs)} pages/documents -> {len(chunks)} chunks")

    # 2. Stockage des données brutes
    stored = document_store.save_chunks(chunks, reset=reset)
    print(f"💾 {stored} chunks enregistrés dans {settings.DOCUMENTS_DB}")

    result: Dict[str, object] = {"documents": len(docs), "chunks": len(chunks)}

    # 3a. Représentation vectorielle
    if vectors:
        vector_index.build_index(chunks, reset=reset)
        result["vector"] = vector_index.stats()

    # 3b. Représentation sous forme de graphe
    if graph:
        graph_index.build_graph(chunks, reset=reset)
        result["graph"] = graph_index.stats()

    result["seconds"] = round(time.time() - t0, 1)
    print(f"✅ Ingestion terminée : {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion des documents du RAG")
    parser.add_argument("--data-dir", default=None, help=f"dossier des documents (défaut: {settings.DATA_DIR})")
    parser.add_argument("--reset", action="store_true", help="repartir de zéro (efface stockage et index)")
    parser.add_argument("--graph", action="store_true", help="construire aussi le graphe de connaissances (lent : 1 appel LLM par chunk)")
    parser.add_argument("--no-vectors", action="store_true", help="ne pas reconstruire l'index vectoriel")
    args = parser.parse_args()

    run_ingestion(args.data_dir, reset=args.reset, vectors=not args.no_vectors, graph=args.graph)


if __name__ == "__main__":
    main()
