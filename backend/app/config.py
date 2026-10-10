from dataclasses import dataclass


@dataclass
class Settings:
    # Paths
    DATA_DIR: str = "data/pdfs"
    CHROMA_DIR: str = "chroma_db"

    # Models (Ollama)
    CHAT_MODEL: str = "llama3.1"
    EMBEDDING_MODEL: str = "nomic-embed-text"

    # Retrieval
    RETRIEVAL_K: int = 12
    FINAL_K: int = 4

    # Chunking
    CHUNK_SIZE: int = 350
    CHUNK_OVERLAP: int = 60
    RERANK_ENABLED: bool = False



settings = Settings()
