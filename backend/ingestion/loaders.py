import os
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyMuPDFLoader,
    TextLoader,
    Docx2txtLoader,
)

from backend.config import settings
from backend.ingestion.figures import docx_visual_documents, pdf_visual_documents
from backend.ingestion.manifest import doc_metadata
from backend.ingestion.media import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS, media_documents


TEXT_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def load_single_file(file_path: str) -> List[Document]:
    """
    Charge un seul fichier selon son extension
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        loader = PyMuPDFLoader(file_path)

    elif ext in {".txt", ".md"}:
        loader = TextLoader(file_path, encoding="utf-8")

    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)

    elif ext in AUDIO_EXTENSIONS | VIDEO_EXTENSIONS:
        loader = None  # transcription Whisper (+ images de la vidéo si VISION_ENABLED)

    else:
        raise ValueError(f"Extension non supportée: {ext}")

    docs = loader.load() if loader else media_documents(file_path)

    # Multimodal : images des PDF/DOCX décrites par un modèle de vision (désactivé par défaut)
    if settings.VISION_ENABLED and ext == ".pdf":
        docs += pdf_visual_documents(file_path)
    elif settings.VISION_ENABLED and ext == ".docx":
        docs += docx_visual_documents(file_path)

    # Ajout de métadonnées propres (+ role/topic/reviewed lus dans data/manifest.csv)
    access = doc_metadata(os.path.basename(file_path))
    for d in docs:
        d.metadata["source"] = os.path.basename(file_path)
        d.metadata["file_type"] = ext.replace(".", "")
        d.metadata.update(access)

    return docs


def load_all_documents(data_dir: str) -> List[Document]:
    """
    Parcourt récursivement un dossier et charge tous les documents supportés
    """
    all_docs: List[Document] = []

    for root, _, files in os.walk(data_dir):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                continue

            file_path = os.path.join(root, file)
            print(f"📄 Chargement : {file_path}")

            try:
                docs = load_single_file(file_path)
                all_docs.extend(docs)
            except Exception as e:
                print(f"❌ Erreur fichier {file_path} → {e}")

    return all_docs
