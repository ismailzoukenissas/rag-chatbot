"""Contrôle qualité du graphe de connaissances (étape 2).

    python -m eval.check_graph

Vérifie :
  1. ontologie   : aucun type ni aucune relation hors de backend/indexing/ontology.py
  2. traçabilité : chaque chunk_id cité par un nœud ou un lien existe dans documents.db
  3. couverture  : tous les chunks ont été traités ; chaque document a des entités
  4. orphelins   : part des nœuds sans aucun lien (signalée, seuil d'alerte)
  5. rejets      : ce que le LLM a proposé hors ontologie ou hors texte (information)
Code de sortie 1 si une vérification bloquante échoue.
"""
import collections
import sys

from backend.indexing import graph_index
from backend.indexing.ontology import ENTITY_TYPES, RELATIONS
from backend.storage import document_store

MAX_ORPHAN_RATIO = 0.25  # alerte au-delà de 25 % de nœuds isolés


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    g = graph_index.load_graph()
    if g is None:
        print("❌ Pas de graphe : python -m backend.ingestion.pipeline --graph --no-vectors")
        return 1

    chunks = {d.metadata["chunk_id"]: d for d in document_store.all_chunks()}
    ok = True

    def check(cond: bool, label: str, detail: str = "", blocking: bool = True) -> None:
        nonlocal ok
        mark = "✅" if cond else ("❌" if blocking else "⚠️ ")
        print(f"{mark} {label}" + (f" : {detail}" if detail else ""))
        if blocking and not cond:
            ok = False

    print(f"Graphe : {g.number_of_nodes()} nœuds, {g.number_of_edges()} liens\n")

    # 1. Ontologie
    bad_types = collections.Counter(a.get("type") for _, a in g.nodes(data=True) if a.get("type") not in ENTITY_TYPES)
    bad_rels = collections.Counter(r for _, _, a in g.edges(data=True) for r in a.get("relations", []) if r not in RELATIONS)
    check(not bad_types, "Types dans l'ontologie", dict(bad_types.most_common(5)) if bad_types else "")
    check(not bad_rels, "Relations dans l'ontologie", dict(bad_rels.most_common(5)) if bad_rels else "")

    # 2. Traçabilité
    cited = {c for _, a in g.nodes(data=True) for c in a.get("chunk_ids", [])}
    cited |= {c for _, _, a in g.edges(data=True) for c in a.get("chunk_ids", [])}
    missing = cited - set(chunks)
    check(not missing, "Traçabilité chunk_id -> documents.db",
          f"{len(cited) - len(missing)}/{len(cited)} retrouvés" + (f", ex. {sorted(missing)[:3]}" if missing else ""))

    # 3. Couverture
    processed = set(g.graph.get("processed", []))
    todo = set(chunks) - processed
    check(not todo, "Tous les chunks traités", f"{len(set(chunks) & processed)}/{len(chunks)}")
    by_source = collections.defaultdict(set)
    for cid in cited & set(chunks):
        by_source[chunks[cid].metadata.get("source")].add(cid)
    for src in sorted({d.metadata.get("source") for d in chunks.values()}):
        n = len(by_source.get(src, ()))
        check(n > 0, f"Entités extraites de « {src} »", f"{n} chunk(s)")

    # 4. Orphelins
    orphans = [n for n in g.nodes if g.degree(n) == 0]
    ratio = len(orphans) / max(g.number_of_nodes(), 1)
    check(ratio <= MAX_ORPHAN_RATIO, "Nœuds isolés", f"{len(orphans)} ({ratio:.0%}), seuil {MAX_ORPHAN_RATIO:.0%}",
          blocking=False)

    # Information
    types = collections.Counter(a.get("type") for _, a in g.nodes(data=True))
    rels = collections.Counter(r for _, _, a in g.edges(data=True) for r in a.get("relations", []))
    print(f"\nTypes     : {dict(types.most_common())}")
    print(f"Relations : {dict(rels.most_common())}")
    rejected = g.graph.get("rejected", {})
    if rejected:
        print(f"Rejets    : {sum(rejected.values())} -> {dict(sorted(rejected.items(), key=lambda x: -x[1]))}")

    print("\n" + ("✅ GRAPHE CONFORME" if ok else "❌ GRAPHE NON CONFORME"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
