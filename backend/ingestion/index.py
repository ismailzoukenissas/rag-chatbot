import os
import shutil
from typing import Optional
from langchain_chroma import Chroma

from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings

from backend.app.config import settings
from backend.ingestion.loaders import load_all_documents
from backend.ingestion.chunking import split_documents


def get_embeddings():
    return OllamaEmbeddings(model=settings.EMBEDDING_MODEL)


def load_index() -> Chroma:
    if not os.path.exists(settings.CHROMA_DIR):
        raise FileNotFoundError(
            f"Index introuvable: {settings.CHROMA_DIR}. Lance rebuild_index(reset=True) d'abord."
        )

    return Chroma(
        persist_directory=settings.CHROMA_DIR,
        embedding_function=get_embeddings(),
        collection_name="rag_docs",
    )


def rebuild_index(data_dir: Optional[str] = None, reset: bool = False) -> Chroma:
    data_dir = data_dir or settings.DATA_DIR

    if reset and os.path.exists(settings.CHROMA_DIR):
        shutil.rmtree(settings.CHROMA_DIR, ignore_errors=True)

    docs = load_all_documents(data_dir)
    chunks = split_documents(docs)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=settings.CHROMA_DIR,
        collection_name="rag_docs",
    )
    return vectordb
