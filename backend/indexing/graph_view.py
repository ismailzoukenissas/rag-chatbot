"""Visualisation interactive du graphe de connaissances (page HTML).

    python -m backend.indexing.graph_view                  # tout le graphe -> graph_db/graph.html, ouvert dans le navigateur
    python -m backend.indexing.graph_view --role guest     # seulement ce qu'un invité peut voir (sans le guide interne)
    python -m backend.indexing.graph_view --no-orphans     # masque les nœuds sans lien
    python -m backend.indexing.graph_view --no-open        # génère le fichier sans l'ouvrir

Couleur = type de l'ontologie, taille = nombre de liens, flèche = relation (étiquette).
Survol d'un nœud ou d'un lien : les pages du cours d'où il a été extrait.
La page utilise la bibliothèque vis-network (chargée depuis internet à l'ouverture).
"""
import argparse
import html
import json
import os
import sys
import webbrowser
from collections import defaultdict

from backend.access import allowed_doc_roles
from backend.config import settings
from backend.indexing import graph_index
from backend.indexing.ontology import ENTITY_TYPES
from backend.storage import document_store

COLORS = {
    "Concept": "#4e79a7", "Modele": "#f28e2b", "Operation": "#e15759", "Outil": "#76b7b2",
    "Personne": "#59a14f", "Organisation": "#edc948", "Regle": "#b07aa1", "Evenement": "#ff9da7",
}


def _pages(chunk_ids, chunks) -> str:
    """'cours.pdf p.3, p.4 ; talk.mp3 2:15, 19:02 ; notes.md' à partir des chunk_ids."""
    from backend.rag.citations import locator

    by_src = defaultdict(dict)  # source -> {clé de tri: texte}
    for cid in chunk_ids:
        d = chunks.get(cid)
        if d is None:
            continue
        loc = locator(d)
        if isinstance(loc, int):
            by_src[d.metadata.get("source")][loc] = f"p.{loc}"
        elif loc:  # horodatage audio/vidéo, trié par secondes
            by_src[d.metadata.get("source")][int(d.metadata.get("start_s", 0))] = loc
        else:
            by_src[d.metadata.get("source")]
    return " ; ".join(
        f"{src} " + ", ".join(v for _, v in sorted(locs.items())) if locs else str(src)
        for src, locs in sorted(by_src.items())
    )


def build_data(role=None, orphans=True) -> dict:
    g = graph_index.load_graph()
    if g is None:
        raise SystemExit("Pas de graphe : python -m backend.ingestion.pipeline --graph")
    chunks = {d.metadata["chunk_id"]: d for d in document_store.all_chunks()}
    allowed = None if role is None else document_store.chunk_ids_for_roles(allowed_doc_roles(role))

    def visible(ids):
        return list(ids) if allowed is None else [c for c in ids if c in allowed]

    edges = []
    for u, v, a in g.edges(data=True):
        ids = visible(a.get("chunk_ids", []))
        if ids:
            rels = ", ".join(a.get("relations", []))
            edges.append({"from": u, "to": v, "label": rels, "arrows": "to",
                          "title": f"{g.nodes[u]['label']} —[{rels}]→ {g.nodes[v]['label']}\nSource : {_pages(ids, chunks)}"})
    linked = {e["from"] for e in edges} | {e["to"] for e in edges}

    nodes = []
    for n, a in g.nodes(data=True):
        ids = visible(a.get("chunk_ids", []))
        if not ids or (not orphans and n not in linked):
            continue
        degree = sum(1 for e in edges if n in (e["from"], e["to"]))
        etype = a.get("type", "Concept")
        nodes.append({"id": n, "label": a.get("label", n), "group": etype, "value": 1 + degree,
                      "color": COLORS.get(etype, "#999999"),
                      "title": f"{a.get('label', n)}  ({etype}, {degree} lien(s))\nSource : {_pages(ids, chunks)}"})
    return {"nodes": nodes, "edges": edges}


PAGE = """<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>Graphe de connaissances</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
 body{margin:0;font-family:system-ui,sans-serif;background:#fafafa}
 header{padding:10px 16px;background:#fff;border-bottom:1px solid #ddd;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 h1{font-size:16px;margin:0} .stat{color:#666;font-size:13px}
 input{padding:5px 8px;border:1px solid #ccc;border-radius:6px;width:200px}
 .legend{display:flex;gap:10px;flex-wrap:wrap;font-size:12px}
 .legend span{display:inline-flex;align-items:center;gap:4px}
 .legend i{width:11px;height:11px;border-radius:50%;display:inline-block}
 #net{height:calc(100vh - 58px)}
 div.vis-tooltip{white-space:pre-line;font-size:12px;max-width:420px}
</style></head><body>
<header>
 <h1>Graphe de connaissances</h1><span class="stat">__STATS__</span>
 <input id="q" placeholder="Rechercher une entité…" oninput="find(this.value)">
 <div class="legend">__LEGEND__</div>
</header>
<div id="net"></div>
<script>
const data = __DATA__;
const nodes = new vis.DataSet(data.nodes), edges = new vis.DataSet(data.edges);
const net = new vis.Network(document.getElementById('net'), {nodes, edges}, {
  nodes:{shape:'dot', scaling:{min:8,max:34}, font:{size:13}},
  edges:{font:{size:10, align:'middle', color:'#555'}, color:{color:'#aaa', highlight:'#333'}, smooth:{type:'continuous'}},
  physics:{solver:'forceAtlas2Based', forceAtlas2Based:{gravitationalConstant:-60, springLength:110}, stabilization:{iterations:250}},
  interaction:{hover:true, tooltipDelay:120}
});
function find(text){
  text = text.trim().toLowerCase();
  if(!text){ net.unselectAll(); return; }
  const hit = data.nodes.filter(n => n.label.toLowerCase().includes(text)).map(n => n.id);
  net.selectNodes(hit);
  if(hit.length) net.focus(hit[0], {scale:1.3, animation:true});
}
</script></body></html>"""


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Visualiser le graphe de connaissances")
    parser.add_argument("--role", choices=["guest", "staff"], default=None, help="ne montrer que ce que ce rôle peut voir")
    parser.add_argument("--no-orphans", action="store_true", help="masquer les nœuds sans lien")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(settings.GRAPH_PATH) or ".", "graph.html"))
    parser.add_argument("--no-open", action="store_true", help="ne pas ouvrir le navigateur")
    args = parser.parse_args()

    data = build_data(args.role, orphans=not args.no_orphans)
    legend = "".join(f'<span><i style="background:{COLORS[t]}"></i>{t}</span>' for t in ENTITY_TYPES)
    stats = f"{len(data['nodes'])} entités, {len(data['edges'])} relations" + (f" · vue {args.role}" if args.role else " · vue complète")
    # « </ » échappé : un libellé extrait par le LLM ne peut pas fermer la balise <script>
    page = (PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
                .replace("__LEGEND__", legend).replace("__STATS__", html.escape(stats)))
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"✅ {stats} -> {os.path.abspath(args.out)}")
    if not args.no_open:
        webbrowser.open("file://" + os.path.abspath(args.out))


if __name__ == "__main__":
    main()
