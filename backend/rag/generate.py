from typing import List
from langchain_core.documents import Document
from langchain_ollama import ChatOllama

from backend.app.config import settings
from backend.rag.prompts import ANSWER_PROMPT
from backend.rag.retriever import retrieve
from backend.rag.reranker import rerank
from backend.rag.citations import format_sources

from backend.rag.memory import save_message, get_recent_messages, get_summary
from backend.rag.summarizer import update_summary


def _docs_to_context(docs: List[Document]) -> str:
    parts = []
    for d in docs:
        src = d.metadata.get("source", "?")
        page = d.metadata.get("page", "?")
        parts.append(f"[Source: {src}, page {page}]\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def answer_question(question: str, session_id: str = "default"):
    # 1) Sauvegarder le message user tout de suite
    save_message(session_id, "user", question)

    # 2) Charger mémoire
    summary = get_summary(session_id) or ""
    recent = get_recent_messages(session_id, limit=6)

    # 3) Retrieval + (option) rerank
    candidates = retrieve(question, settings.RETRIEVAL_K)

    if getattr(settings, "RERANK_ENABLED", True):
        top_docs = rerank(question, candidates, settings.FINAL_K)
    else:
        top_docs = candidates[: settings.FINAL_K]

    # 4) Construire le contexte RAG
    context = _docs_to_context(top_docs)

    # 5) Construire bloc mémoire
    memory_block = ""
    if summary:
        memory_block += f"\nRÉSUMÉ CONVERSATION:\n{summary}\n"

    if recent:
        conv = "\n".join([f"{m['role'].upper()}: {m['content']}" for m in recent])
        memory_block += f"\nDERNIERS MESSAGES:\n{conv}\n"

    # 6) Prompt final
    prompt = ANSWER_PROMPT.format(
        context=context + "\n" + memory_block,
        question=question,
    )

    # 7) Génération
    llm = ChatOllama(model=settings.CHAT_MODEL, temperature=0.2)
    response = llm.invoke(prompt)
    answer = response.content.strip()

    # 8) Sauvegarder réponse assistant
    save_message(session_id, "assistant", answer)

    # 9) Mettre à jour résumé (tu peux optimiser plus tard)
    update_summary(session_id, question, answer)

    return {
        "answer": answer,
        "sources": format_sources(top_docs),
    }
