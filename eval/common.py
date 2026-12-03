"""Outils partagés par les scripts d'évaluation."""
import json
import os
import sys
import unicodedata
from typing import Dict, Iterable, List, Optional

from langchain_core.documents import Document

from backend.access import DOC_ROLES_FOR
from backend.ingestion.manifest import load_manifest

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(EVAL_DIR, "results")
GOLD = os.path.join(EVAL_DIR, "gold.jsonl")
GOLD_EXTENDED = os.path.join(EVAL_DIR, "gold_extended.jsonl")
ABSTAIN_MESSAGE = "Je ne sais pas, ce n'est pas dans mes documents."


def utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def load_jsonl(path: str) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fold(text: str) -> str:
    """Minuscules, sans accents : la comparaison du gold set ignore casse et accents."""
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


def display_page(doc: Document) -> Optional[int]:
    """Page affichée (à partir de 1). PyMuPDF stocke la page à partir de 0."""
    page = doc.metadata.get("page")
    return None if page is None or page == "" or int(page) < 0 else int(page) + 1


def is_hit(doc: Document, item: dict) -> bool:
    """Le chunk vient-il du bon fichier ET d'une page acceptée ?"""
    if doc.metadata.get("source") != item.get("answer_source"):
        return False
    pages = item.get("answer_pages") or []
    return not pages or display_page(doc) in pages


def expected_answer(item: dict, role: str, manifest: Optional[Dict[str, dict]] = None) -> bool:
    """La question doit-elle recevoir une réponse pour ce rôle ? (sinon : abstention attendue).
    Le rôle requis se déduit du manifeste, il n'est pas recopié dans le gold set."""
    src = item.get("answer_source")
    if not src:
        return False
    manifest = load_manifest() if manifest is None else manifest
    doc_role = (manifest.get(src) or {}).get("role") or "staff"
    return doc_role in DOC_ROLES_FOR.get(role, ())


def contains_all(answer: str, must_contain: Iterable[str]) -> List[str]:
    """Éléments de must_contain absents de la réponse ('a|b' = a ou b)."""
    text = fold(answer)
    return [m for m in must_contain if not any(fold(alt).strip() in text for alt in m.split("|"))]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple:
    """Intervalle de confiance de Wilson à 95 % pour une proportion (fiable même sur petit échantillon)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def isolate_conversations() -> str:
    """Les évaluations écrivent leurs sessions dans une base TEMPORAIRE, jamais dans conversations.db :
    l'historique réel de l'utilisateur n'est pas pollué par des centaines de questions de test."""
    import tempfile
    from backend.config import settings
    settings.CONVERSATIONS_DB = os.path.join(tempfile.mkdtemp(prefix="rag_eval_"), "conversations.db")
    return settings.CONVERSATIONS_DB
