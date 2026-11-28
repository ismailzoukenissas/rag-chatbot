"""Point d'accès unique aux modèles Ollama (chat + embeddings)."""
import json
import re
from typing import Any, Iterator, Optional

from langchain_ollama import ChatOllama, OllamaEmbeddings

from backend.config import settings


def get_chat_model(
    temperature: Optional[float] = None,
    json_mode: bool = False,
    max_tokens: Optional[int] = None,
) -> ChatOllama:
    return ChatOllama(
        model=settings.CHAT_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.LLM_TEMPERATURE if temperature is None else temperature,
        format="json" if json_mode else None,
        num_predict=max_tokens or settings.MAX_ANSWER_TOKENS,
        num_ctx=settings.LLM_CONTEXT_TOKENS,
        keep_alive=settings.LLM_KEEP_ALIVE,  # évite de recharger le modèle (plusieurs secondes) à chaque question
    )


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        keep_alive=settings.LLM_KEEP_ALIVE,
    )


def complete(prompt: str, temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
    """Envoie un prompt au LLM et renvoie le texte de la réponse."""
    return get_chat_model(temperature, max_tokens=max_tokens).invoke(prompt).content.strip()


def stream(prompt: str, temperature: Optional[float] = None) -> Iterator[str]:
    """Renvoie la réponse du LLM morceau par morceau, dès qu'il la génère."""
    for chunk in get_chat_model(temperature).stream(prompt):
        if chunk.content:
            yield chunk.content


def complete_json(prompt: str, max_tokens: int = 1024) -> Any:
    """Demande une réponse JSON au LLM. Renvoie None si elle est illisible."""
    raw = get_chat_model(temperature=0.0, json_mode=True, max_tokens=max_tokens).invoke(prompt).content
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return None


def warm_up() -> None:
    """Charge les modèles en mémoire au démarrage de l'API, pour que la 1re question soit rapide."""
    try:
        get_embeddings().embed_query("warm-up")
        get_chat_model(max_tokens=1).invoke("ok")
        print(f"🔥 Modèles chargés : {settings.CHAT_MODEL} + {settings.EMBEDDING_MODEL} sur {settings.OLLAMA_BASE_URL}")
    except Exception as e:
        print(f"⚠️  Préchargement des modèles impossible ({e}). Ollama est-il lancé ?")
