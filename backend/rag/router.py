"""Routeur (étape 6) : choisit la représentation selon la forme de la question, sans appel LLM.

Règles, dans l'ordre :
  1. relation  : « lien / relation / différence entre », « qui a développé », « types de », « composé de »…
                 ET au moins une entité du graphe nommée dans la question            -> graph
  2. exact     : syntaxe SQL, termes entre guillemets, sigles en majuscules, chiffres -> hybrid (BM25 aide)
  3. définition: « qu'est-ce que », « c'est quoi », « comment fonctionne », « définis »… -> hybrid
     (et non vector seul : sur une requête courte comme « c'est quoi olap », l'embedding est faible
     et BM25 retrouve le terme exact ; mesuré à l'étape 3, l'hybride n'est jamais moins bon)
  4. sinon                                                                            -> hybrid
Repli : si le meilleur score cosinus de la source choisie est sous FLOOR, on essaie la source de repli ;
si elle reste sous FLOOR, l'abstention est décidée par le pipeline (sans appel LLM).
"""
import re
import unicodedata
from typing import Dict, List, Optional, Tuple

from backend.access import GUEST
from backend.config import settings
from backend.indexing import graph_index
from backend.rag.retrieval import RetrievalResult, retrieve

FALLBACK = {"graph": "hybrid", "vector": "hybrid", "hybrid": "graph"}

RELATION_PATTERNS = [
    r"\b(lien|liens|relation|relations|rapport)\b.*\b(entre|avec)\b",
    r"\bdifference(s)? entre\b", r"\bcompar", r"\bversus\b|\bvs\b",
    r"\bqui a (developpe|cree|concu|invente|ecrit)\b", r"\b(developpe|cree|concu) par\b",
    r"\b(types?|sortes?|familles?|categories?) (de|des|d')", r"\bcompose(e)? de\b", r"\bfait partie\b",
    r"\b(inverse|contraire|oppose) d", r"\best-il lie\b|\best-elle liee\b|\blie(e)? a\b",
]
EXACT_PATTERNS = [
    # « cube » seul n'est pas un mot-clé : le cube OLAP est une notion du cours (GROUP BY CUBE reste couvert)
    r"\b(select|group by|rollup|case when|where|order by|sql|syntaxe|requete)\b",
    r"[\"«].+[\"»]", r"\d",
]
DEFINITION_PATTERNS = [
    r"\bqu.est.ce qu", r"\bc.?est (quoi|qoui|koi|quio)\b", r"\bkesako\b",r"\bcomment (fonctionne|marche)\b", r"\bdefini", r"\bque (fait|signifie|veut dire)\b",
    r"\bexplique", r"\ba quoi sert\b",
]


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def _has_acronym(question: str) -> bool:
    return bool(re.search(r"\b[A-Z]{2,}[A-Z0-9-]*\b", question))


def graph_entities(question: str) -> List[str]:
    g = graph_index.load_graph()
    return [] if g is None else graph_index.find_entities(g, question, use_llm=False)


def route(question: str) -> Dict[str, object]:
    """Décision du routeur : {'mode', 'rule', 'entities'} (aucun appel LLM)."""
    q = _fold(question)
    if any(re.search(p, q) for p in RELATION_PATTERNS):
        ents = graph_entities(question)
        if ents:
            return {"mode": "graph", "rule": "relation", "entities": ents[:5]}
        return {"mode": "hybrid", "rule": "relation sans entité du graphe", "entities": []}
    if any(re.search(p, q) for p in EXACT_PATTERNS) or _has_acronym(question) and not any(re.search(p, q) for p in DEFINITION_PATTERNS):
        return {"mode": "hybrid", "rule": "terme exact", "entities": []}
    if any(re.search(p, q) for p in DEFINITION_PATTERNS):
        return {"mode": "hybrid", "rule": "définition", "entities": []}
    return {"mode": "hybrid", "rule": "défaut", "entities": []}


def answer_route(question: str, role: str = GUEST) -> Tuple[RetrievalResult, list, float, dict]:
    """Applique la route, avec repli si la source choisie ne trouve rien d'assez pertinent."""
    from backend.rag.pipeline import select  # import local : pipeline importe aussi ce module

    decision = route(question)
    tried: List[Dict[str, object]] = []
    mode: Optional[str] = decision["mode"]
    best_result = None
    for attempt in (mode, FALLBACK[mode]):
        try:
            found = retrieve(question, attempt, settings.RETRIEVAL_K, role=role)
        except FileNotFoundError:  # graphe absent : on passe au repli
            tried.append({"mode": attempt, "best_score": None, "error": "index absent"})
            continue
        top, best = select(question, found)
        tried.append({"mode": attempt, "best_score": round(best, 3)})
        if best_result is None or best > best_result[2]:
            best_result = (found, top, best)
        if best >= settings.FLOOR and top:
            break
    found, top, best = best_result if best_result else (RetrievalResult(mode), [], 0.0)
    info = {**decision, "used": found.mode, "fallback_used": found.mode != decision["mode"], "tried": tried}
    return found, top, best, info
