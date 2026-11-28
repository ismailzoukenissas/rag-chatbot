"""Représentation sous forme de graphe de connaissances (NetworkX).

- Nœuds  : entités extraites par le LLM (clé = nom normalisé).
- Arêtes : relations entre entités (source -[relation]-> cible).
Chaque nœud et chaque arête garde la liste des chunk_ids d'où il provient,
ce qui permet de revenir au texte original et de citer les sources.
"""
import json
import os
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

import networkx as nx
from langchain_core.documents import Document

from backend.config import settings
from backend.llm.client import complete_json
from backend.llm.prompts import GRAPH_EXTRACTION_PROMPT, QUERY_ENTITIES_PROMPT

_cache: Dict[str, object] = {"graph": None, "mtime": None}


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
def normalize(name: str) -> str:
    """'Roll-Up ' -> 'roll-up' ; enlève les accents pour faciliter les correspondances."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", name).strip().lower()


def _add_unique(values: List[str], value: str) -> None:
    if value and value not in values:
        values.append(value)


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def extract_triples(text: str) -> Tuple[List[dict], List[dict]]:
    data = complete_json(GRAPH_EXTRACTION_PROMPT.format(text=text)) or {}
    entities = [e for e in data.get("entities", []) if isinstance(e, dict) and e.get("name")]
    relations = [
        r for r in data.get("relations", [])
        if isinstance(r, dict) and r.get("source") and r.get("target") and r.get("relation")
    ]
    return entities, relations


def _add_entity(g: nx.DiGraph, name: str, etype: str, chunk_id: str) -> Optional[str]:
    key = normalize(str(name))
    if len(key) < 2:
        return None
    if key not in g:
        g.add_node(key, label=str(name).strip(), type=etype or "concept", chunk_ids=[])
    _add_unique(g.nodes[key]["chunk_ids"], chunk_id)
    return key


def build_graph(chunks: List[Document], reset: bool = False) -> nx.DiGraph:
    g = nx.DiGraph() if reset else (load_graph() or nx.DiGraph())

    for i, chunk in enumerate(chunks, start=1):
        cid = chunk.metadata["chunk_id"]
        print(f"🕸️  Graphe : chunk {i}/{len(chunks)}")
        try:
            entities, relations = extract_triples(chunk.page_content)
        except Exception as e:  # un chunk raté ne doit pas bloquer toute l'ingestion
            print(f"   ⚠️  extraction échouée ({e})")
            continue

        for e in entities:
            _add_entity(g, e["name"], str(e.get("type", "")), cid)

        for r in relations:
            src = _add_entity(g, r["source"], "", cid)
            tgt = _add_entity(g, r["target"], "", cid)
            if not src or not tgt or src == tgt:
                continue
            if not g.has_edge(src, tgt):
                g.add_edge(src, tgt, relations=[], chunk_ids=[])
            _add_unique(g.edges[src, tgt]["relations"], str(r["relation"]).strip())
            _add_unique(g.edges[src, tgt]["chunk_ids"], cid)

    save_graph(g)
    return g


# --------------------------------------------------------------------------- #
# Persistance
# --------------------------------------------------------------------------- #
def save_graph(g: nx.DiGraph) -> None:
    os.makedirs(os.path.dirname(settings.GRAPH_PATH) or ".", exist_ok=True)
    data = {
        "nodes": [{"id": n, **attrs} for n, attrs in g.nodes(data=True)],
        "edges": [{"source": u, "target": v, **attrs} for u, v, attrs in g.edges(data=True)],
    }
    with open(settings.GRAPH_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    _cache.update(graph=g, mtime=os.path.getmtime(settings.GRAPH_PATH))


def load_graph() -> Optional[nx.DiGraph]:
    """Charge le graphe depuis le disque (avec cache, rechargé si le fichier change)."""
    if not os.path.exists(settings.GRAPH_PATH):
        return None
    mtime = os.path.getmtime(settings.GRAPH_PATH)
    if _cache["graph"] is not None and _cache["mtime"] == mtime:
        return _cache["graph"]

    with open(settings.GRAPH_PATH, encoding="utf-8") as f:
        data = json.load(f)
    g = nx.DiGraph()
    for node in data["nodes"]:
        g.add_node(node.pop("id"), **node)
    for edge in data["edges"]:
        g.add_edge(edge.pop("source"), edge.pop("target"), **edge)
    _cache.update(graph=g, mtime=mtime)
    return g


# --------------------------------------------------------------------------- #
# Requêtes
# --------------------------------------------------------------------------- #
def find_entities(g: nx.DiGraph, question: str, use_llm: bool = True) -> List[str]:
    """Trouve les nœuds du graphe mentionnés dans la question."""
    q = normalize(question)
    q_words = set(re.findall(r"\w+", q))

    matches = [
        n for n in g.nodes
        if len(n) >= 3 and (re.search(rf"\b{re.escape(n)}\b", q) or set(n.split()) <= q_words)
    ]

    if not matches and use_llm:
        data = complete_json(QUERY_ENTITIES_PROMPT.format(question=question)) or {}
        for name in data.get("entities", []):
            key = normalize(str(name))
            if key in g:
                matches.append(key)
            else:  # correspondance partielle : 'olap' trouve 'cube olap'
                matches.extend(n for n in g.nodes if len(key) >= 3 and key in n)

    # les entités les plus connectées d'abord
    return sorted(set(matches), key=lambda n: g.degree(n), reverse=True)


def query_graph(question: str, max_facts: Optional[int] = None, use_llm: bool = True) -> Dict[str, list]:
    """Renvoie les entités trouvées, les faits (relations) autour d'elles et les chunk_ids liés."""
    g = load_graph()
    if g is None:
        raise FileNotFoundError(
            f"Graphe introuvable: {settings.GRAPH_PATH}. "
            "Lance d'abord : python -m backend.ingestion.pipeline --reset --graph"
        )
    max_facts = max_facts or settings.GRAPH_MAX_FACTS

    seeds = find_entities(g, question, use_llm=use_llm)
    facts: List[str] = []
    chunk_scores: Dict[str, int] = {}

    def score(ids: List[str], weight: int) -> None:
        for cid in ids:
            chunk_scores[cid] = chunk_scores.get(cid, 0) + weight

    for node in seeds:
        score(g.nodes[node].get("chunk_ids", []), 3)
        # voisins sortants et entrants (1 saut)
        edges = list(g.out_edges(node, data=True)) + list(g.in_edges(node, data=True))
        for u, v, attrs in edges:
            for rel in attrs.get("relations", []):
                fact = f"{g.nodes[u]['label']} —[{rel}]→ {g.nodes[v]['label']}"
                if fact not in facts:
                    facts.append(fact)
            score(attrs.get("chunk_ids", []), 1)

    ranked = sorted(chunk_scores, key=chunk_scores.get, reverse=True)
    return {
        "entities": [g.nodes[n]["label"] for n in seeds],
        "facts": facts[:max_facts],
        "chunk_ids": ranked,
    }


def stats() -> dict:
    g = load_graph()
    if g is None:
        return {"nodes": 0, "edges": 0}
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges()}
