"""Étape 3 : mesure de la recherche (Recall@k, MRR) selon la taille des chunks et la méthode.

    python -m eval.retrieval_eval                         # tailles 200, 400, 800, 1200
    python -m eval.retrieval_eval --sizes 300:50,800:150 --min-chars 50
    python -m eval.retrieval_eval --sizes 800:150 --rerank  # ajoute « hybrid+rerank » (1 appel LLM par question)

Pour chaque configuration, les chunks sont recalculés et indexés dans un ChromaDB TEMPORAIRE
(chroma_db/ n'est jamais touché). Seules les questions qui ont une réponse sont mesurées,
sans filtre de rôle : on mesure la qualité de la recherche, pas les droits.

Une question est « trouvée » au rang r si le r-ième chunk vient du bon fichier ET d'une page acceptée.
"""
import argparse
import contextlib
import io
import json
import os
import statistics
import tempfile
import time
from datetime import datetime
from typing import Dict, List

from langchain_chroma import Chroma

from backend.config import settings
from backend.indexing.vector_index import CHROMA_SETTINGS
from backend.ingestion.chunking import split_documents
from backend.ingestion.freshness import is_stale
from backend.ingestion.loaders import load_all_documents
from backend.llm.client import get_embeddings
from backend.rag.bm25 import BM25Index
from backend.rag.fusion import rrf
from backend.rag.reranker import rerank
from eval.common import GOLD_EXTENDED, RESULTS_DIR, is_hit, load_jsonl, utf8_stdout

KS = tuple(sorted({1, 4, settings.FINAL_K, 12}))  # inclut toujours FINAL_K
METHODS = ("vector", "bm25", "hybrid")
RERANKED = "hybrid+rerank"


def first_hit_rank(docs, item) -> int:
    for rank, d in enumerate(docs, start=1):
        if is_hit(d, item):
            return rank
    return 0


def evaluate_config(docs, questions, q_vectors, size: int, overlap: int, min_chars: int,
                    with_rerank: bool = False) -> Dict[str, dict]:
    chunks = [c for c in split_documents(docs, size, overlap) if len(c.page_content.strip()) >= min_chars]
    depth = max(KS)
    rankings: Dict[str, List[list]] = {m: [] for m in METHODS + ((RERANKED,) if with_rerank else ())}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db = Chroma(persist_directory=tmp, embedding_function=get_embeddings(), collection_name="eval",
                    client_settings=CHROMA_SETTINGS)
        for i in range(0, len(chunks), 64):
            batch = chunks[i : i + 64]
            db.add_documents(batch, ids=[f"{c.metadata['chunk_id']}_{c.metadata['chunk_index']}" for c in batch])
        bm25 = BM25Index(chunks)
        for item, vec in zip(questions, q_vectors):
            vec_docs = db.similarity_search_by_vector(vec, k=depth)
            bm_docs = [d for d, _ in bm25.search(item["question"], depth)]
            rankings["vector"].append(vec_docs)
            rankings["bm25"].append(bm_docs)
            hybrid = [d for d, _ in rrf([vec_docs, bm_docs])][:depth]
            rankings["hybrid"].append(hybrid)
            if with_rerank:  # comme le pipeline : le LLM choisit FINAL_K candidats parmi RETRIEVAL_K
                cands = hybrid[: settings.RETRIEVAL_K]
                top = rerank(item["question"], cands, settings.FINAL_K)
                rankings[RERANKED].append(top + [d for d in hybrid if not any(d is t for t in top)])
        del db

    out = {}
    for method, ranks_per_q in rankings.items():
        ranks = [first_hit_rank(docs_q, item) for docs_q, item in zip(ranks_per_q, questions)]
        out[method] = {
            **{f"recall@{k}": sum(1 for r in ranks if 0 < r <= k) / len(ranks) for k in KS},
            "mrr": sum(1 / r for r in ranks if r) / len(ranks),
            "missed": [q["id"] for q, r in zip(questions, ranks) if not 0 < r <= settings.FINAL_K],
        }
    out["_chunks"] = {"count": len(chunks), "avg_chars": int(statistics.mean(len(c.page_content) for c in chunks))}
    return out


def main() -> None:
    utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sizes", default="200:40,400:80,800:150,1200:200", help="taille:chevauchement,...")
    parser.add_argument("--min-chars", type=int, default=0, help="ignorer les chunks plus courts (pages presque vides)")
    parser.add_argument("--gold", default=GOLD_EXTENDED)
    parser.add_argument("--rerank", action="store_true", help="mesurer aussi l'hybride + reranking LLM (lent)")
    args = parser.parse_args()

    questions = [q for q in load_jsonl(args.gold) if q.get("answer_source")]
    with contextlib.redirect_stdout(io.StringIO()):
        docs = [d for d in load_all_documents(settings.DATA_DIR) if not is_stale(d.metadata.get("reviewed"))]
    print(f"{len(questions)} questions avec réponse, {len(docs)} pages, embeddings via {settings.OLLAMA_BASE_URL}\n")
    q_vectors = get_embeddings().embed_documents([q["question"] for q in questions])

    results = {}
    for spec in args.sizes.split(","):
        size, overlap = (int(x) for x in spec.split(":"))
        t0 = time.time()
        res = evaluate_config(docs, questions, q_vectors, size, overlap, args.min_chars, args.rerank)
        results[spec] = res
        c = res["_chunks"]
        print(f"=== chunk {size} / chevauchement {overlap} : {c['count']} chunks, {c['avg_chars']} car. en moyenne "
              f"({time.time() - t0:.0f} s)")
        print(f"{'méthode':13} " + " ".join(f"{'R@' + str(k):>6}" for k in KS) + f" {'MRR':>6}  ratées (top {settings.FINAL_K})")
        for m in [m for m in res if not m.startswith("_")]:
            r = res[m]
            print(f"{m:13} " + " ".join(f"{r[f'recall@{k}']:6.0%}" for k in KS) + f" {r['mrr']:6.2f}  {', '.join(r['missed']) or '-'}")
        print()

    best = max(((s, m) for s in results for m in results[s] if not m.startswith("_")),
               key=lambda sm: (results[sm[0]][sm[1]][f"recall@{settings.FINAL_K}"], results[sm[0]][sm[1]]["mrr"]))
    print(f"Meilleure configuration (Recall@{settings.FINAL_K}, puis MRR) : chunk {best[0]}, méthode {best[1]}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"retrieval_{datetime.now():%Y%m%d_%H%M}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"min_chars": args.min_chars, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"Résultats : {path}")


if __name__ == "__main__":
    main()
