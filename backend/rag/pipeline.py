"""Orchestration RAG : mémoire -> recherche -> (rerank) -> contexte -> LLM -> réponse.

Pour la vitesse, un seul appel au LLM est fait pendant que l'utilisateur attend :
la génération de la réponse. Le résumé de la conversation est mis à jour en
arrière-plan, et seulement tous les SUMMARY_EVERY échanges.
"""
import threading
from dataclasses import dataclass
from typing import Iterator, List, Optional

from langchain_core.documents import Document

from backend.config import settings
from backend.llm.client import complete, stream
from backend.llm.prompts import ANSWER_PROMPT
from backend.llm.summarizer import update_summary
from backend.rag.citations import format_sources
from backend.rag.reranker import rerank
from backend.rag.retrieval import RetrievalResult, retrieve
from backend.storage.conversation_store import (
    count_messages,
    get_recent_messages,
    get_summary,
    save_message,
)

MAX_MEMORY_CHARS = 400  # tronque les anciens messages : un prompt plus court = une réponse plus rapide


@dataclass
class PreparedQuestion:
    question: str
    session_id: str
    prompt: str
    found: RetrievalResult
    top_docs: List[Document]

    def metadata(self) -> dict:
        return {
            "mode": self.found.mode,
            "sources": format_sources(self.top_docs),
            "entities": self.found.entities,
            "facts": self.found.facts,
        }


def _docs_to_context(docs: List[Document]) -> str:
    parts = []
    for d in docs:
        src = d.metadata.get("source", "?")
        page = d.metadata.get("page", "?")
        parts.append(f"[Source: {src}, page {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def _memory_block(session_id: str) -> str:
    block = ""
    summary = get_summary(session_id)
    if summary:
        block += f"\nRÉSUMÉ CONVERSATION:\n{summary}\n"
    recent = get_recent_messages(session_id, limit=settings.MEMORY_MESSAGES)
    if recent:
        conv = "\n".join(f"{m['role'].upper()}: {m['content'][:MAX_MEMORY_CHARS]}" for m in recent)
        block += f"\nDERNIERS MESSAGES:\n{conv}\n"
    return block


def prepare(question: str, session_id: str, mode: Optional[str] = None) -> PreparedQuestion:
    """Tout ce qui précède la génération : mémoire, recherche, rerank, construction du prompt."""
    memory = _memory_block(session_id)
    save_message(session_id, "user", question)

    found = retrieve(question, mode, settings.RETRIEVAL_K)

    if settings.RERANK_ENABLED:
        top_docs = rerank(question, found.docs, settings.FINAL_K)
    else:
        top_docs = found.docs[: settings.FINAL_K]

    context = _docs_to_context(top_docs)
    if found.facts:
        context += "\n\nFAITS DU GRAPHE DE CONNAISSANCES:\n" + "\n".join(f"- {f}" for f in found.facts)
    context += "\n" + memory

    prompt = ANSWER_PROMPT.format(context=context, question=question)
    return PreparedQuestion(question, session_id, prompt, found, top_docs)


def finish(prepared: PreparedQuestion, answer: str) -> None:
    """Enregistre la réponse ; met à jour le résumé en arrière-plan si nécessaire."""
    save_message(prepared.session_id, "assistant", answer)

    every = settings.SUMMARY_EVERY
    exchanges = count_messages(prepared.session_id) // 2
    if every > 0 and exchanges % every == 0:
        threading.Thread(
            target=update_summary,
            args=(prepared.session_id, prepared.question, answer),
            daemon=True,
        ).start()


def answer_question(question: str, session_id: str = "default", mode: Optional[str] = None) -> dict:
    prepared = prepare(question, session_id, mode)
    answer = complete(prepared.prompt)
    finish(prepared, answer)
    return {"answer": answer, **prepared.metadata()}


def stream_answer(prepared: PreparedQuestion) -> Iterator[str]:
    """Génère la réponse morceau par morceau, puis l'enregistre une fois terminée."""
    parts: List[str] = []
    for token in stream(prepared.prompt):
        parts.append(token)
        yield token
    finish(prepared, "".join(parts).strip())
