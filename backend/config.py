"""Configuration centrale, lue depuis le fichier .env (avec des valeurs par défaut)."""
import os
from dataclasses import dataclass, field

from dotenv import dotenv_values, load_dotenv

# Une variable déjà définie dans le terminal PASSE AVANT le .env (load_dotenv ne l'écrase pas).
# Piège fréquent : un ancien $env:OLLAMA_BASE_URL masque le nouveau lien Colab du .env -> on prévient.
_WATCHED = ("OLLAMA_BASE_URL", "EMBEDDING_BASE_URL", "CHAT_MODEL", "EMBEDDING_MODEL")
for _name, _value in dotenv_values().items():
    _shell = os.environ.get(_name)
    if _name in _WATCHED and _shell is not None and _value is not None and _shell.strip() != _value.strip():
        print(f"⚠️  {_name} du terminal ({_shell}) masque celui du .env ({_value}). "
              f"Pour utiliser le .env : « set {_name}= » (invite de commandes cmd) ou "
              f"« Remove-Item Env:{_name} » (PowerShell), puis relancez.")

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
    MANIFEST_PATH: str = field(default_factory=lambda: _env("MANIFEST_PATH", "data/manifest.csv"))  # role/topic/reviewed
    CHUNK_SIZE: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 800))
    CHUNK_OVERLAP: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))
    FRESHNESS_DAYS: int = field(default_factory=lambda: _env_int("FRESHNESS_DAYS", 365))  # FR-02

    # 1b. Multimodal : figures et pages scannées des PDF décrites par un modèle de vision
    VISION_ENABLED: bool = field(default_factory=lambda: _env_bool("VISION_ENABLED", False))
    VISION_MODEL: str = field(default_factory=lambda: _env("VISION_MODEL", "qwen2.5vl:7b"))
    VISION_MIN_PX: int = field(default_factory=lambda: _env_int("VISION_MIN_PX", 150))  # plus petit = icône
    VISION_REPEAT_LIMIT: int = field(default_factory=lambda: _env_int("VISION_REPEAT_LIMIT", 3))  # sur N pages ou + = fond/logo
    VISION_OCR_MIN_CHARS: int = field(default_factory=lambda: _env_int("VISION_OCR_MIN_CHARS", 30))  # moins = page scannée
    VISION_CACHE: str = field(default_factory=lambda: _env("VISION_CACHE", "data/figure_cache.json"))

    # 1c. Audio / vidéo : transcription Whisper locale (pip install faster-whisper)
    WHISPER_MODEL: str = field(default_factory=lambda: _env("WHISPER_MODEL", "small"))  # tiny|base|small|medium|large-v3
    WHISPER_LANGUAGE: str = field(default_factory=lambda: _env("WHISPER_LANGUAGE", ""))  # vide = détection auto ; "fr", "en"... pour forcer
    WHISPER_DEVICE: str = field(default_factory=lambda: _env("WHISPER_DEVICE", "auto"))  # auto | cpu | cuda
    WHISPER_COMPUTE_TYPE: str = field(default_factory=lambda: _env("WHISPER_COMPUTE_TYPE", "int8"))
    # Vocabulaire du domaine, pour que Whisper écrive bien les termes techniques
    WHISPER_PROMPT: str = field(default_factory=lambda: _env("WHISPER_PROMPT", "Cours : data warehouse, cube OLAP, roll-up, drill-down, slicing, dicing, pivot, PostgreSQL."))
    TRANSCRIPT_CACHE: str = field(default_factory=lambda: _env("TRANSCRIPT_CACHE", "data/transcript_cache.json"))
    VIDEO_FRAME_EVERY: int = field(default_factory=lambda: _env_int("VIDEO_FRAME_EVERY", 30))  # 1 image / N s
    VIDEO_FRAME_DIFF: float = field(default_factory=lambda: float(_env("VIDEO_FRAME_DIFF", "12")))  # écart min entre 2 plans

    # 2. Stockage
    DOCUMENTS_DB: str = field(default_factory=lambda: _env("DOCUMENTS_DB", "documents.db"))
    CONVERSATIONS_DB: str = field(default_factory=lambda: _env("CONVERSATIONS_DB", "conversations.db"))

    # 3. Représentations (vecteurs + graphe)
    CHROMA_DIR: str = field(default_factory=lambda: _env("CHROMA_DIR", "chroma_db"))
    CHROMA_COLLECTION: str = "rag_docs"
    GRAPH_PATH: str = field(default_factory=lambda: _env("GRAPH_PATH", "graph_db/graph.json"))

    # 4. RAG / requêtes
    RETRIEVAL_MODE: str = field(default_factory=lambda: _env("RETRIEVAL_MODE", "hybrid"))  # vector | graph | hybrid | auto
    RETRIEVAL_K: int = field(default_factory=lambda: _env_int("RETRIEVAL_K", 12))
    FINAL_K: int = field(default_factory=lambda: _env_int("FINAL_K", 6))
    RERANK_ENABLED: bool = field(default_factory=lambda: _env_bool("RERANK_ENABLED", False))
    GRAPH_MAX_FACTS: int = field(default_factory=lambda: _env_int("GRAPH_MAX_FACTS", 12))
    GRAPH_RRF_WEIGHT: float = field(default_factory=lambda: float(_env("GRAPH_RRF_WEIGHT", "0.0")))  # poids du graphe dans l'hybride
    # FR-04 : abstention SANS appel au LLM si la meilleure similarité cosinus question/chunk est sous FLOOR.
    # Valeur calibrée avec : python -m eval.try_floors
    FLOOR: float = field(default_factory=lambda: float(_env("FLOOR", "0.60")))

    # 5. LLM (Ollama) — local par défaut, ou distant (ex. Colab GPU via un tunnel)
    OLLAMA_BASE_URL: str = field(default_factory=lambda: _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"))
    # Embeddings sur un autre serveur que le LLM. Conseillé avec Colab : nomic-embed-text est léger et
    # donne les mêmes vecteurs en local, sans l'aller-retour du tunnel (0,3 à 5 s) à chaque question.
    # Vide = même serveur que OLLAMA_BASE_URL.
    EMBEDDING_BASE_URL: str = field(default_factory=lambda: (_env("EMBEDDING_BASE_URL", "").strip().rstrip("/")
                                                             or _env("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")))
    CHAT_MODEL: str = field(default_factory=lambda: _env("CHAT_MODEL", "llama3.1"))
    EMBEDDING_MODEL: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "nomic-embed-text"))
    LLM_TEMPERATURE: float = field(default_factory=lambda: float(_env("LLM_TEMPERATURE", "0.1")))

    # Vitesse
    MAX_ANSWER_TOKENS: int = field(default_factory=lambda: _env_int("MAX_ANSWER_TOKENS", 512))  # longueur max d'une réponse
    LLM_CONTEXT_TOKENS: int = field(default_factory=lambda: _env_int("LLM_CONTEXT_TOKENS", 4096))
    LLM_KEEP_ALIVE: int = field(default_factory=lambda: _env_int("LLM_KEEP_ALIVE", 1800))  # secondes en mémoire après la dernière question
    SUMMARY_EVERY: int = field(default_factory=lambda: _env_int("SUMMARY_EVERY", 4))  # résumé tous les N échanges (0 = jamais)
    MEMORY_MESSAGES: int = field(default_factory=lambda: _env_int("MEMORY_MESSAGES", 4))

    # Accès : clé qui donne le rôle staff (vide = aucun accès staff). Sans clé = guest.
    STAFF_API_KEY: str = field(default_factory=lambda: _env("STAFF_API_KEY", "").strip())


RETRIEVAL_MODES = ("vector", "graph", "hybrid")

# FR-04 : message EXACT d'abstention (vérifié par eval/evaluate.py)
ABSTAIN_MESSAGE = "Je ne sais pas, ce n'est pas dans mes documents."

settings = Settings()
