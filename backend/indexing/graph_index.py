"""Représentation sous forme de graphe de connaissances (NetworkX).

- Nœuds  : entités extraites par le LLM (clé = nom normalisé).
- Arêtes : relations entre entités (source -[relation]-> cible).
Chaque nœud et chaque arête garde la liste des chunk_ids d'où il provient,
ce qui permet de revenir au texte original et de citer les sources.
"""
import json
import os
import re
import time
import unicodedata
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
from langchain_core.documents import Document

from backend.config import settings
from backend.indexing.ontology import GENERIC_WORDS, MAX_ENTITY_WORDS, canonical_relation, canonical_type, prompt_spec
from backend.llm.client import complete_json
from backend.llm.prompts import GRAPH_EXTRACTION_PROMPT, QUERY_ENTITIES_PROMPT

_cache: Dict[str, object] = {"graph": None, "mtime": None}


# --------------------------------------------------------------------------- #
# Utilitaires
# --------------------------------------------------------------------------- #
_ARTICLES = re.compile(r"^(?:(?:le|la|les|un|une|des|du|de la|de|d|l)\s+)+")


def normalize(name: str) -> str:
    """'Le Roll-Up ' -> 'roll-up'. Minuscules, sans accents, apostrophes -> espace, sans article initial.
    (« l'analyse » et « analyse » donnent la même clé ; « d'analyse » ne devient plus « danalyse ».)"""
    name = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    name = re.sub(r"['’`]", " ", name)
    name = re.sub(r"\s+", " ", name).strip(" .,:;!?\"()[]")
    return _ARTICLES.sub("", name).strip()


def _add_unique(values: List[str], value: str) -> None:
    if value and value not in values:
        values.append(value)


def _words(text: str) -> Set[str]:
    return set(re.findall(r"\w+", normalize(text)))


# --------------------------------------------------------------------------- #
# Construction
# --------------------------------------------------------------------------- #
def _valid_name(name: str, text_words: Set[str]) -> Optional[str]:
    """Raison du rejet d'un nom d'entité, ou None s'il est acceptable."""
    key = normalize(name)
    if len(key) < 2:
        return "nom vide"
    if len(key.split()) > MAX_ENTITY_WORDS:
        return "phrase, pas une entité"
    if re.fullmatch(r"[\d\s/.:-]+", key) or "@" in key:
        return "date, nombre ou e-mail"
    if key in GENERIC_WORDS:
        return "mot trop générique"
    if not _words(name) <= text_words:  # ancrage : chaque mot doit figurer dans le chunk
        return "absent du texte (inventé)"
    return None


def extract_triples(text: str) -> Tuple[List[dict], List[dict], Dict[str, int]]:
    """Appelle le LLM puis ne garde que ce qui respecte l'ontologie et figure dans le texte.
    Renvoie (entités, relations, rejets {raison: nombre})."""
    data = complete_json(GRAPH_EXTRACTION_PROMPT.format(text=text, ontology=prompt_spec())) or {}
    text_words = _words(text)
    rejected: Dict[str, int] = {}

    def reject(reason: str) -> None:
        rejected[reason] = rejected.get(reason, 0) + 1

    entities, types = [], {}
    for e in data.get("entities", []):
        if not isinstance(e, dict) or not e.get("name"):
            continue
        etype = canonical_type(e.get("type", ""))
        why = _valid_name(str(e["name"]), text_words) or (None if etype else "type hors ontologie")
        if why:
            reject(f"entité : {why}")
            continue
        entities.append({"name": str(e["name"]).strip(), "type": etype})
        types[normalize(e["name"])] = etype

    relations = []
    for r in data.get("relations", []):
        if not isinstance(r, dict) or not (r.get("source") and r.get("target") and r.get("relation")):
            continue
        rel = canonical_relation(r["relation"])
        if rel is None:
            reject("relation hors ontologie")
            continue
        bad = _valid_name(str(r["source"]), text_words) or _valid_name(str(r["target"]), text_words)
        if bad:
            reject(f"relation : extrémité {bad}")
            continue
        relations.append({
            "source": str(r["source"]).strip(), "relation": rel, "target": str(r["target"]).strip(),
            "source_type": types.get(normalize(r["source"]), "Concept"),
            "target_type": types.get(normalize(r["target"]), "Concept"),
        })
    return entities, relations, rejected


def _add_entity(g: nx.DiGraph, name: str, etype: str, chunk_id: str) -> Optional[str]:
    key = normalize(str(name))
    if len(key) < 2:
        return None
    if key not in g:
        g.add_node(key, label=str(name).strip(), type=etype or "Concept", chunk_ids=[])
    _add_unique(g.nodes[key]["chunk_ids"], chunk_id)
    return key


MIN_GRAPH_CHARS = 50     # en dessous, le LLM invente des entités absentes du texte
SAVE_EVERY = 10          # sauvegarde régulière : un plantage ne fait pas tout perdre
RETRY_DELAYS = (2, 5, 10)  # secondes entre deux tentatives sur le même chunk
MAX_CONSECUTIVE_FAILS = 3  # au-delà, le serveur LLM est considéré comme injoignable


def _processed_ids(g: nx.DiGraph) -> Set[str]:
    """Chunks déjà traités. Pour un ancien graph.json sans cette liste, on la déduit des nœuds et liens."""
    if "processed" not in g.graph:
        ids: Set[str] = set()
        for _, attrs in g.nodes(data=True):
            ids.update(attrs.get("chunk_ids", []))
        for _, _, attrs in g.edges(data=True):
            ids.update(attrs.get("chunk_ids", []))
        g.graph["processed"] = sorted(ids)
    return set(g.graph["processed"])


def _extract_with_retry(text: str) -> Tuple[List[dict], List[dict], Dict[str, int]]:
    for attempt, delay in enumerate((0,) + RETRY_DELAYS):
        if delay:
            print(f"   ↻ nouvelle tentative dans {delay} s")
            time.sleep(delay)
        try:
            return extract_triples(text)
        except Exception as e:
            last = e
            print(f"   ⚠️  tentative {attempt + 1} échouée ({e})")
    raise last


def build_graph(chunks: List[Document], reset: bool = False) -> nx.DiGraph:
    """Construit le graphe. Sans reset, reprend là où le dernier lancement s'est arrêté."""
    g = nx.DiGraph() if reset else (load_graph() or nx.DiGraph())
    done = set() if reset else _processed_ids(g)
    todo = [c for c in chunks if c.metadata["chunk_id"] not in done]
    print(f"🕸️  Graphe : {len(chunks) - len(todo)} chunks déjà traités, {len(todo)} à faire")
    print(f"🔗 Serveur LLM utilisé : {settings.OLLAMA_BASE_URL} (modèle {settings.CHAT_MODEL})")

    failed: List[str] = []
    consecutive = 0
    for i, chunk in enumerate(todo, start=1):
        cid = chunk.metadata["chunk_id"]
        print(f"🕸️  Graphe : chunk {i}/{len(todo)}")

        if len(chunk.page_content.strip()) < MIN_GRAPH_CHARS:
            print("   ⏭️  trop court, ignoré")
            done.add(cid)
            continue

        try:
            entities, relations, rejected = _extract_with_retry(chunk.page_content)
        except Exception as e:
            failed.append(cid)
            consecutive += 1
            if consecutive >= MAX_CONSECUTIVE_FAILS:
                _save_progress(g, done)
                raise RuntimeError(
                    f"{consecutive} chunks de suite en échec : le serveur LLM ({settings.OLLAMA_BASE_URL}) "
                    f"semble injoignable. Dernière erreur : {e}\n"
                    f"Progression sauvegardée ({len(done)} chunks). Vérifiez OLLAMA_BASE_URL puis relancez "
                    "la même commande SANS --reset pour reprendre."
                ) from e
            continue
        consecutive = 0
        done.add(cid)
        totals = g.graph.setdefault("rejected", {})
        for reason, n in rejected.items():
            totals[reason] = totals.get(reason, 0) + n

        for e in entities:
            _add_entity(g, e["name"], e["type"], cid)

        for r in relations:
            src = _add_entity(g, r["source"], r["source_type"], cid)
            tgt = _add_entity(g, r["target"], r["target_type"], cid)
            if not src or not tgt or src == tgt:
                continue
            if not g.has_edge(src, tgt):
                g.add_edge(src, tgt, relations=[], chunk_ids=[])
            _add_unique(g.edges[src, tgt]["relations"], r["relation"])
            _add_unique(g.edges[src, tgt]["chunk_ids"], cid)

        if i % SAVE_EVERY == 0:
            _save_progress(g, done)

    _save_progress(g, done)
    if failed:
        print(f"⚠️  {len(failed)} chunk(s) en échec, non traités : relancez sans --reset pour les reprendre.")
    return g


def _save_progress(g: nx.DiGraph, done: Set[str]) -> None:
    g.graph["processed"] = sorted(done)
    save_graph(g)


def purge_chunks(chunk_ids: Set[str]) -> int:
    """Retire des chunks du graphe (FR-02) : un nœud ou un lien qui n'a plus aucun chunk disparaît."""
    g = load_graph()
    if g is None or not chunk_ids:
        return 0
    removed = 0
    for n in list(g.nodes):
        ids = [c for c in g.nodes[n].get("chunk_ids", []) if c not in chunk_ids]
        if not ids:
            g.remove_node(n)
            removed += 1
        else:
            g.nodes[n]["chunk_ids"] = ids
    for u, v in list(g.edges):
        ids = [c for c in g.edges[u, v].get("chunk_ids", []) if c not in chunk_ids]
        if not ids:
            g.remove_edge(u, v)
        else:
            g.edges[u, v]["chunk_ids"] = ids
    g.graph["processed"] = [c for c in g.graph.get("processed", []) if c not in chunk_ids]
    save_graph(g)
    return removed


# --------------------------------------------------------------------------- #
# Persistance
# --------------------------------------------------------------------------- #
def save_graph(g: nx.DiGraph) -> None:
    os.makedirs(os.path.dirname(settings.GRAPH_PATH) or ".", exist_ok=True)
    data = {
        "graph": dict(g.graph),  # processed (chunks traités, pour reprendre) + rejected (rejets par raison)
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
    g.graph.update(data.get("graph", {}))
    if "processed" in data:  # ancien format
        g.graph["processed"] = data["processed"]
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


def query_graph(
    question: str,
    max_facts: Optional[int] = None,
    use_llm: bool = True,
    allowed_chunk_ids: Optional[Set[str]] = None,  # None = pas de filtre ; sinon chunks lisibles par le rôle
) -> Dict[str, list]:
    """Renvoie les entités trouvées, les faits (relations) autour d'elles et les chunk_ids liés."""
    g = load_graph()
    if g is None:
        raise FileNotFoundError(
            f"Graphe introuvable: {settings.GRAPH_PATH}. "
            "Lance d'abord : python -m backend.ingestion.pipeline --reset --graph"
        )
    max_facts = max_facts or settings.GRAPH_MAX_FACTS

    # Contrôle d'accès : un nœud ou un lien n'est visible que s'il provient d'au moins un chunk autorisé.
    def visible(ids: List[str]) -> List[str]:
        return list(ids) if allowed_chunk_ids is None else [c for c in ids if c in allowed_chunk_ids]

    seeds = [n for n in find_entities(g, question, use_llm=use_llm) if visible(g.nodes[n].get("chunk_ids", []))]
    facts: List[str] = []
    chunk_scores: Dict[str, int] = {}

    def score(ids: List[str], weight: int) -> None:
        for cid in visible(ids):
            chunk_scores[cid] = chunk_scores.get(cid, 0) + weight

    for node in seeds:
        score(g.nodes[node].get("chunk_ids", []), 3)
        # voisins sortants et entrants (1 saut)
        edges = list(g.out_edges(node, data=True)) + list(g.in_edges(node, data=True))
        for u, v, attrs in edges:
            if not visible(attrs.get("chunk_ids", [])):
                continue  # lien extrait uniquement de documents interdits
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
