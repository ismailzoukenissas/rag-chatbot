"""Point d'accès unique aux modèles Ollama (chat + embeddings)."""
import base64
import json
import re
import time
from functools import lru_cache
from typing import Any, Iterator, Optional

import requests
from langchain_ollama import ChatOllama, OllamaEmbeddings

from backend.config import settings


@lru_cache(maxsize=16)
def get_chat_model(
    temperature: Optional[float] = None,
    json_mode: bool = False,
    max_tokens: Optional[int] = None,
) -> ChatOllama:
    """Client du LLM, créé une seule fois par réglage : créer un client Ollama coûte ~0,8 s
    (chargement des certificats SSL), ce qui s'ajoutait à chaque question."""
    return ChatOllama(
        model=settings.CHAT_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
        temperature=settings.LLM_TEMPERATURE if temperature is None else temperature,
        format="json" if json_mode else None,
        num_predict=max_tokens or settings.MAX_ANSWER_TOKENS,
        num_ctx=settings.LLM_CONTEXT_TOKENS,
        keep_alive=settings.LLM_KEEP_ALIVE,  # évite de recharger le modèle (plusieurs secondes) à chaque question
    )


class _CachedQueryEmbeddings(OllamaEmbeddings):
    """Embeddings Ollama dont embed_query est mis en cache : une question est vectorisée une seule
    fois, alors que la recherche ET le score d'abstention en ont besoin."""

    def embed_query(self, text: str) -> list:
        return list(_embed_query_cached(self.model, self.base_url, text))


@lru_cache(maxsize=4)
def _embeddings(model: str, base_url: str) -> _CachedQueryEmbeddings:
    return _CachedQueryEmbeddings(model=model, base_url=base_url, keep_alive=settings.LLM_KEEP_ALIVE)


@lru_cache(maxsize=512)
def _embed_query_cached(model: str, base_url: str, text: str) -> tuple:
    return tuple(OllamaEmbeddings.embed_query(_embeddings(model, base_url), text))


def get_embeddings() -> OllamaEmbeddings:
    """Client d'embeddings, créé une seule fois (même raison que get_chat_model)."""
    return _embeddings(settings.EMBEDDING_MODEL, settings.EMBEDDING_BASE_URL)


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


def describe_image(image: bytes, prompt: str, max_tokens: int = 500) -> str:
    """Envoie une image (PNG/JPEG) et un prompt au modèle de vision, renvoie sa réponse texte.

    Tunnel Colab : Cloudflare coupe une requête après 100 s (HTTP 524). Le 1er appel d'une session
    charge le modèle sur le GPU et peut dépasser ce délai ; Ollama finit quand même de le charger,
    donc on réessaie quelques fois."""
    payload = {
        "model": settings.VISION_MODEL,
        "prompt": prompt,
        "images": [base64.b64encode(image).decode("ascii")],
        "stream": False,
        "keep_alive": settings.LLM_KEEP_ALIVE,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
    }
    for attempt in range(1, 6):
        resp = requests.post(f"{settings.OLLAMA_BASE_URL}/api/generate", json=payload, timeout=300)
        if resp.status_code != 524 or attempt == 5:
            break
        print(f"   ⏳ délai Cloudflare dépassé (modèle en cours de chargement ?), nouvel essai {attempt + 1}/5 dans 20 s...",
              flush=True)
        time.sleep(20)
    if resp.status_code == 524:
        raise RuntimeError("HTTP 524 : le modèle met plus de 100 s à répondre à travers le tunnel")
    if resp.status_code in (502, 503, 530) and "cloudflare" in resp.text.lower():
        raise RuntimeError(f"HTTP {resp.status_code} : tunnel Colab injoignable (session expirée ?)")
    if resp.status_code != 200:
        raise RuntimeError(f"HTTP {resp.status_code} : {resp.text[:200]}")
    return resp.json().get("response", "").strip()


def warm_up() -> None:
    """Charge les modèles en mémoire au démarrage de l'API, pour que la 1re question soit rapide."""
    try:
        get_embeddings().embed_query("warm-up")
        get_chat_model(max_tokens=1).invoke("ok")
        print(f"🔥 Modèles chargés : {settings.CHAT_MODEL} sur {settings.OLLAMA_BASE_URL} + "
              f"{settings.EMBEDDING_MODEL} sur {settings.EMBEDDING_BASE_URL}")
    except Exception as e:
        print(f"⚠️  Préchargement des modèles impossible ({e}). Ollama est-il lancé ?")
