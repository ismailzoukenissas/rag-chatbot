"""Configuration centrale, lue depuis le fichier .env (avec des valeurs par défaut)."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # 1. Ingestion
    DATA_DIR: str = field(default_factory=lambda: _env("DATA_DIR", "data/pdfs"))
    CHUNK_SIZE: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    CHUNK_OVERLAP: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))

    # 2. Stockage
    DOCUMENTS_DB: str = field(default_factory=lambda: _env("DOCUMENTS_DB", "documents.db"))
    CONVERSATIONS_DB: str = field(default_factory=lambda: _env("CONVERSATIONS_DB", "conversations.db"))

    # 3. Représentations (vecteurs + graphe)
    CHROMA_DIR: str = field(default_factory=lambda: _env("CHROMA_DIR", "chroma_db"))
    CHROMA_COLLECTION: str = "rag_docs"
    GRAPH_PATH: str = field(default_factory=lambda: _env("GRAPH_PATH", "graph_db/graph.json"))

    # 4. RAG / requêtes
    RETRIEVAL_MODE: str = field(default_factory=lambda: _env("RETRIEVAL_MODE", "vector"))  # vector | graph | hybrid
    RETRIEVAL_K: int = field(default_factory=lambda: _env_int("RETRIEVAL_K", 12))
    FINAL_K: int = field(default_factory=lambda: _env_int("FINAL_K", 4))
    RERANK_ENABLED: bool = field(default_factory=lambda: _env_bool("RERANK_ENABLED", False))
    GRAPH_MAX_FACTS: int = field(default_factory=lambda: _env_int("GRAPH_MAX_FACTS", 12))

    # 5. LLM (Ollama) — local par défaut, ou distant (ex. Colab GPU via un tunnel)
    OLLAMA_BASE_URL: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"))
    CHAT_MODEL: str = field(default_factory=lambda: _env("CHAT_MODEL", "llama3.1"))
    EMBEDDING_MODEL: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "nomic-embed-text"))
    LLM_TEMPERATURE: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.2")))

    # Vitesse
    MAX_ANSWER_TOKENS: int = field(default_factory=lambda: _env_int("MAX_ANSWER_TOKENS", 512))  # longueur max d'une réponse
    LLM_CONTEXT_TOKENS: int = field(default_factory=lambda: _env_int("LLM_CONTEXT_TOKENS", 4096))
    LLM_KEEP_ALIVE: int = field(default_factory=lambda: _env_int("LLM_KEEP_ALIVE", 1800))  # secondes en mémoire après la dernière question
    SUMMARY_EVERY: int = field(default_factory=lambda: _env_int("SUMMARY_EVERY", 4))  # résumé tous les N échanges (0 = jamais)
    MEMORY_MESSAGES: int = field(default_factory=lambda: _env_int("MEMORY_MESSAGES", 4))


RETRIEVAL_MODES = ("vector", "graph", "hybrid")

settings = Settings()
