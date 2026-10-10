from langchain_ollama import ChatOllama

from backend.app.config import settings
from backend.rag.memory import get_summary, set_summary


def update_summary(session_id: str, new_user_msg: str, new_assistant_msg: str):
    """
    Met à jour un résumé existant avec les nouveaux messages.
    """
    old = get_summary(session_id) or ""

    llm = ChatOllama(model=settings.CHAT_MODEL, temperature=0.2)

    prompt = f"""
Tu es un assistant qui maintient un résumé court d'une conversation.
But: garder seulement les infos importantes (objectifs, contraintes, décisions).
Résumé actuel:
{old}

Nouveaux messages:
User: {new_user_msg}
Assistant: {new_assistant_msg}

Écris un nouveau résumé court (max 8 lignes):
""".strip()

    summary = llm.invoke(prompt).content.strip()
    set_summary(session_id, summary)
