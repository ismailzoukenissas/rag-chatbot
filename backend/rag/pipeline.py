"""Orchestration RAG : recherche -> (rerank) -> score de pertinence -> FLOOR -> LLM -> citations.

1. recherche (vecteurs / BM25 / graphe, fusion RRF), filtrée par rôle ;
2. score de pertinence = similarité cosinus question/chunk ;
3. si le meilleur score est sous FLOOR : abstention immédiate, SANS appeler le LLM (FR-04) ;
4. sinon, le LLM répond à partir des extraits, en citant [fichier p.X] (FR-01) ;
5. la mémoire de conversation est passée à part : elle aide à comprendre la question,
   ce n'est jamais une source.
Un seul appel LLM pendant que l'utilisateur attend ; le résumé est mis à jour en arrière-plan.
"""
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from typing import Iterator, List, Optional

from langchain_core.documents import Document

from backend.access import GUEST
from backend.config import ABSTAIN_MESSAGE, settings
from backend.llm.client import complete, stream
from backend.llm.prompts import ANSWER_PROMPT
from backend.llm.summarizer import update_summary
from backend.rag.citations import finalize_answer, format_sources, label
from backend.rag.fusion import chunk_key
from backend.rag.relevance import cosine_scores
from backend.rag.reranker import rerank
from backend.rag.retrieval import RetrievalResult, retrieve
from backend.storage.conversation_store import count_messages, get_recent_messages, get_summary, save_message

MAX_MEMORY_CHARS = 400  # tronque les anciens messages : un prompt plus court = une réponse plus rapide


@dataclass
class PreparedQuestion:
    question: str
    session_id: str
    prompt: str
    found: RetrievalResult
    top_docs: List[Document]
    best_score: float = 0.0
    abstain: bool = False
    route: dict = field(default_factory=dict)

    def metadata(self) -> dict:
        return {
            "mode": self.found.mode,
            "sources": [] if self.abstain else format_sources(self.top_docs),
            "entities": self.found.entities,
            "facts": [] if self.abstain else self.found.facts,
            "best_score": round(self.best_score, 3),
            "floor": settings.FLOOR,
            "abstained": self.abstain,
            "route": self.route,
            "retrieved": format_sources(self.top_docs),  # extraits examinés, même en cas d'abstention (évaluation)
        }


def _docs_to_context(docs: List[Document]) -> str:
    return "\n\n---\n\n".join(f"{label(d)}\n{d.page_content}" for d in docs)


def _history(session_id: str) -> str:
    parts = []
    summary = get_summary(session_id)
    if summary:
        parts.append(f"Résumé : {summary}")
    for m in get_recent_messages(session_id, limit=settings.MEMORY_MESSAGES):
        parts.append(f"{m['role'].upper()}: {m['content'][:MAX_MEMORY_CHARS]}")
    return "\n".join(parts) or "(aucun)"


def select(question: str, found: RetrievalResult) -> tuple:
    """Choisit les extraits donnés au LLM et calcule le meilleur score de pertinence."""
    if settings.RERANK_ENABLED and found.docs:
        # Si AUCUN des candidats n'atteint FLOOR, le top choisi par le reranker ne l'atteindra pas non plus :
        # l'abstention est certaine, on économise l'appel au LLM du reranker.
        if max(cosine_scores(question, found.docs), default=0.0) < settings.FLOOR:
            top = found.docs[: settings.FINAL_K]
        else:
            top = rerank(question, found.docs, settings.FINAL_K)
    else:
        top = found.docs[: settings.FINAL_K]
    scores = cosine_scores(question, top)
    for d, s in zip(top, scores):
        found.scores.setdefault(chunk_key(d), {})["cosine"] = round(s, 3)
    return top, max(scores, default=0.0)


FOLLOW_UP = re.compile(
    r"^\s*(et|mais|donc|alors|aussi|je parle|je veux dire|plus|precise|developpe|explique|pourquoi|"
    r"comment ca|c'est-a-dire|par exemple)\b"
    r"|\b(il|elle|ils|elles|ca|cela|ceci|celui|celle|ce dernier|le meme|la meme)\b"
    r"|\bcette (methode|notion|operation|couche)\b",
    re.IGNORECASE,
)


def search_query(question: str, session_id: str) -> str:
    """Requête de recherche. Une question de suivi (« et pour le drill-down ? », « je parle de... »,
    « explique-le ») est complétée par la question précédente, pour garder le sujet de la conversation.
    La question posée au LLM, elle, reste inchangée."""
    folded = unicodedata.normalize("NFKD", question).encode("ascii", "ignore").decode().lower()
    if not FOLLOW_UP.search(folded) and len(folded.split()) > 3:
        return question
    previous = [m["content"] for m in get_recent_messages(session_id, limit=settings.MEMORY_MESSAGES) if m["role"] == "user"]
    return f"{previous[-1]} {question}" if previous else question


def prepare(question: str, session_id: str, mode: Optional[str] = None, role: str = GUEST) -> PreparedQuestion:
    """Tout ce qui précède la génération : recherche, score, décision FLOOR, construction du prompt."""
    route = {}
    query = search_query(question, session_id)
    if (mode or settings.RETRIEVAL_MODE) == "auto":
        from backend.rag.router import answer_route
        found, top, best, route = answer_route(query, role)
    else:
        found = retrieve(query, mode, settings.RETRIEVAL_K, role=role)
        top, best = select(query, found)
    if query != question:
        route = {**route, "search_query": query}

    history = _history(session_id)
    save_message(session_id, "user", question)

    abstain = best < settings.FLOOR or not top
    facts = ""
    if found.facts:
        facts = "\nFAITS DU GRAPHE (à citer avec l'extrait d'où ils viennent) :\n" + "\n".join(f"- {f}" for f in found.facts) + "\n"
    labels = ", ".join(dict.fromkeys(label(d) for d in top))
    prompt = ANSWER_PROMPT.format(
        context=_docs_to_context(top), facts=facts, history=history, question=question,
        abstain=ABSTAIN_MESSAGE, labels=labels,
    )
    return PreparedQuestion(question, session_id, prompt, found, top, best, abstain, route)


def finish(prepared: PreparedQuestion, raw_answer: str) -> str:
    """Normalise la réponse (abstention, citations), l'enregistre, met à jour le résumé en arrière-plan."""
    if prepared.abstain:
        answer = ABSTAIN_MESSAGE
    else:
        answer, prepared.abstain = finalize_answer(raw_answer, prepared.top_docs)
    save_message(prepared.session_id, "assistant", answer)

    every = settings.SUMMARY_EVERY
    if every > 0 and (count_messages(prepared.session_id) // 2) % every == 0:
        threading.Thread(
            target=update_summary, args=(prepared.session_id, prepared.question, answer), daemon=True,
        ).start()
    return answer


def answer_question(question: str, session_id: str = "default", mode: Optional[str] = None, role: str = GUEST) -> dict:
    prepared = prepare(question, session_id, mode, role=role)
    raw = "" if prepared.abstain else complete(prepared.prompt)  # FR-04 : pas d'appel LLM sous FLOOR
    answer = finish(prepared, raw)
    return {"answer": answer, "llm_called": bool(raw), **prepared.metadata()}


def stream_answer(prepared: PreparedQuestion) -> Iterator[str]:
    """Génère la réponse morceau par morceau, puis l'enregistre une fois terminée.
    Sous FLOOR, renvoie directement le message d'abstention, sans appeler le LLM."""
    if prepared.abstain:
        finish(prepared, "")
        yield ABSTAIN_MESSAGE
        return
    parts: List[str] = []
    for token in stream(prepared.prompt):
        parts.append(token)
        yield token
    streamed = "".join(parts).strip()
    final = finish(prepared, streamed)
    if final.startswith(streamed) and final[len(streamed):].strip():
        yield final[len(streamed):]  # citations ajoutées après coup (« Sources consultées : ... »)
