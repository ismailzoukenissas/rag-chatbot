from backend.llm.client import complete
from backend.llm.prompts import SUMMARY_PROMPT
from backend.storage.conversation_store import get_summary, set_summary


def update_summary(session_id: str, new_user_msg: str, new_assistant_msg: str):
    """Met à jour le résumé de la conversation avec les nouveaux messages."""
    prompt = SUMMARY_PROMPT.format(
        old=get_summary(session_id) or "",
        user_msg=new_user_msg,
        assistant_msg=new_assistant_msg,
    )
    set_summary(session_id, complete(prompt, max_tokens=200))
