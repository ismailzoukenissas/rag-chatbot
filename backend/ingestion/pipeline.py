"""Pipeline d'ingestion : documents -> chunks -> stockage -> vecteurs (+ graphe).

Utilisation :
    python -m backend.ingestion.pipeline --reset            # vecteurs seulement
    python -m backend.ingestion.pipeline --reset --graph    # vecteurs + graphe
"""
import argparse
import os
import time
from datetime import date
from typing import Dict, List, Optional

from langchain_core.documents import Document

from backend.config import settings
from backend.indexing import graph_index, vector_index
from backend.ingestion.chunking import split_documents
from backend.ingestion.freshness import is_stale, parse_day, purge_chunks, purge_source, purge_stale
from backend.ingestion.gate import scan_text
from backend.ingestion.loaders import load_all_documents
from backend.ingestion.manifest import doc_metadata, load_manifest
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
    today: Optional[date] = None,
) -> Dict[str, object]:
    t0 = time.time()
    data_dir = data_dir or settings.DATA_DIR

    # 1. Ingestion : chargement + découpage
    docs = load_all_documents(data_dir)
    if not docs:
        raise ValueError(f"Aucun document supporté trouvé dans {data_dir}")

    # Étape 7 : défense en profondeur, un document contenant une injection de prompt n'est pas indexé
    texts: Dict[str, List[str]] = {}
    for d in docs:
        texts.setdefault(d.metadata["source"], []).append(d.page_content)
    suspicious = {src: scan_text("\n".join(t)) for src, t in texts.items()}
    suspicious = {src: f for src, f in suspicious.items() if f}
    for src, findings in suspicious.items():
        print(f"🚫 Injection suspectée, non indexé : {src} ({', '.join(x['rule'] for x in findings)})")
    docs = [d for d in docs if d.metadata["source"] not in suspicious]

    # FR-02 : un document périmé n'est pas ingéré
    stale = sorted({d.metadata["source"] for d in docs if is_stale(d.metadata.get("reviewed"), today)})
    for src in stale:
        print(f"⏭️  Périmé, non ingéré (revu il y a plus de {settings.FRESHNESS_DAYS} j) : {src}")
    docs = [d for d in docs if d.metadata["source"] not in stale]
    if not docs:
        raise ValueError("Tous les documents sont périmés : mettez à jour 'reviewed' dans data/manifest.csv")

    chunks = _dedupe(split_documents(docs))
    print(f"✂️  {len(docs)} pages/documents -> {len(chunks)} chunks")

    # Purge : documents périmés déjà stockés + anciens chunks d'un document modifié
    purged = purge_stale(today)
    # Document supprimé du dossier (ou devenu suspect) : retiré des 3 stockages, sinon il resterait citable
    present = {f for _, _, files in os.walk(data_dir) for f in files}
    for src in sorted(document_store.chunk_ids_by_source()):
        if src not in present or src in suspicious:
            why = "fichier supprimé" if src not in present else "injection suspectée"
            print(f"🗑️  {src} ({why}) : retiré des index {purge_source(src)}")
            purged.append(src)
    if not reset:
        new_ids: Dict[str, set] = {}
        for c in chunks:
            new_ids.setdefault(c.metadata["source"], set()).add(c.metadata["chunk_id"])
        old = document_store.chunk_ids_by_source()
        outdated = set().union(*[old.get(src, set()) - ids for src, ids in new_ids.items()])
        if outdated:
            print(f"🧹 {len(outdated)} ancien(s) chunk(s) remplacé(s) : {purge_chunks(outdated)}")

    # 2. Stockage des données brutes
    stored = document_store.save_chunks(chunks, reset=reset)
    print(f"💾 {stored} chunks enregistrés dans {settings.DOCUMENTS_DB}")

    result: Dict[str, object] = {"documents": len(docs), "chunks": len(chunks), "stale": stale, "purged": purged,
                                "rejected_injection": sorted(suspicious)}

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


def apply_manifest() -> Dict[str, object]:
    """Applique data/manifest.csv (role/topic/reviewed) aux chunks DÉJÀ indexés,
    dans documents.db et ChromaDB, sans recalculer les embeddings."""
    manifest = load_manifest()
    updates = {
        d.metadata["chunk_id"]: doc_metadata(d.metadata.get("source", ""), manifest)
        for d in document_store.all_chunks()
    }
    result = {
        "documents_db": document_store.update_metadata(updates),
        "chroma": vector_index.update_metadata(updates),
        "purged": purge_stale(),  # une date 'reviewed' trop ancienne purge le document
    }
    print(f"🏷️  Manifeste appliqué : {result}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingestion des documents du RAG")
    parser.add_argument("--metadata-only", action="store_true",
                        help="appliquer seulement data/manifest.csv aux chunks déjà indexés (rapide, sans LLM)")
    parser.add_argument("--data-dir", default=None, help=f"dossier des documents (défaut: {settings.DATA_DIR})")
    parser.add_argument("--reset", action="store_true", help="repartir de zéro (efface stockage et index)")
    parser.add_argument("--graph", action="store_true", help="construire aussi le graphe de connaissances (lent : 1 appel LLM par chunk)")
    parser.add_argument("--no-vectors", action="store_true", help="ne pas reconstruire l'index vectoriel")
    parser.add_argument("--today", default=None, help="date du jour AAAA-MM-JJ pour tester la fraîcheur (FR-02)")
    parser.add_argument("--purge-stale", action="store_true", help="purger seulement les documents périmés")
    args = parser.parse_args()
    today = parse_day(args.today) if args.today else None

    if args.purge_stale:
        print(f"Documents purgés : {purge_stale(today)}")
        return

    if args.metadata_only:
        apply_manifest()
        return
    run_ingestion(args.data_dir, reset=args.reset, vectors=not args.no_vectors, graph=args.graph, today=today)


if __name__ == "__main__":
    main()
