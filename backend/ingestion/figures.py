"""Images des documents -> texte indexable, via un modèle de vision (Ollama).

Le reste du pipeline ne lit que du texte : chaque image utile devient un Document qui la décrit,
rattaché à sa page. Il est donc découpé, vectorisé, filtré (injection, fraîcheur, rôle) et cité
exactement comme le texte : [cours.pdf p.3], ou [notes.docx] (un .docx n'a pas de pages).

    - figure PDF   : image extraite du PDF, décrite par VISION_MODEL ;
    - page scannée : page PDF sans couche texte, rendue en image puis transcrite (OCR par le même modèle) ;
    - figure DOCX  : image intégrée au .docx (dossier word/media/ du fichier).
Les images des vidéos passent aussi par describe_cached (backend/ingestion/media.py).

Images écartées sans appel au modèle : trop petites (icônes), ou répétées sur VISION_REPEAT_LIMIT
pages ou plus (fond de diapo, logo). Le modèle écarte aussi les images décoratives (réponse DECORATIF).

Les descriptions sont mises en cache (VISION_CACHE), indexées par empreinte de l'image : une
ré-ingestion ne rappelle pas le modèle, et les chunk_id restent stables.
"""
import hashlib
import io
import json
import os
import zipfile
from typing import Dict, List, Optional

import fitz  # PyMuPDF
from langchain_core.documents import Document

from backend.config import settings
from backend.llm.client import describe_image
from backend.llm.prompts import FIGURE_PROMPT, PAGE_OCR_PROMPT

DECORATIVE = "DECORATIF"


class VisionUnavailable(RuntimeError):
    """Le modèle de vision ne répond pas (Ollama arrêté, modèle non téléchargé...)."""


def _load_cache() -> Dict[str, str]:
    try:
        with open(settings.VISION_CACHE, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(cache: Dict[str, str]) -> None:
    os.makedirs(os.path.dirname(settings.VISION_CACHE) or ".", exist_ok=True)
    with open(settings.VISION_CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)


def describe_cached(kind: str, png: bytes, prompt: str = FIGURE_PROMPT) -> Optional[str]:
    """Description d'une image (cache d'abord). None si l'image est décorative.
    Lève VisionUnavailable si le modèle ne répond pas."""
    cache = _load_cache()
    # le prompt fait partie de la clé : le modifier redemande la description
    key = f"{settings.VISION_MODEL}:{kind}:{hashlib.sha1(prompt.encode()).hexdigest()[:8]}:{hashlib.sha1(png).hexdigest()}"
    text = cache.get(key)
    if text is None:
        try:
            text = describe_image(png, prompt)
        except Exception as e:
            raise VisionUnavailable(str(e)) from e
        cache[key] = text
        _save_cache(cache)  # à chaque image : une ingestion interrompue ne perd rien
    text = (text or "").strip()
    return None if not text or text.upper().startswith(DECORATIVE) else text


def warn_unavailable(name: str, error: Exception) -> None:
    print(f"⚠️  Vision indisponible pour {name} ({error}). "
          f"Vérifiez qu'Ollama répond sur {settings.OLLAMA_BASE_URL} et que « {settings.VISION_MODEL} » "
          f"y est téléchargé (ollama pull). Images ignorées.")


# --- PDF -------------------------------------------------------------------------------------

def _to_png(doc: fitz.Document, xref: int) -> bytes:
    """Image du PDF en PNG RGB (Ollama n'accepte pas JPX, JBIG2, CMJN...)."""
    pix = fitz.Pixmap(doc, xref)
    if pix.alpha or pix.n - pix.alpha != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix, 0)  # retire l'alpha et convertit CMJN/gris en RGB
    return pix.tobytes("png")


def _pdf_figures(doc: fitz.Document) -> List[Dict]:
    """Images uniques du PDF, avec les pages (à partir de 0) où elles apparaissent."""
    by_hash: Dict[str, Dict] = {}
    for page_no, page in enumerate(doc):
        for img in page.get_images(full=True):
            xref, width, height = img[0], img[2], img[3]
            if min(width, height) < settings.VISION_MIN_PX:
                continue
            try:
                png = _to_png(doc, xref)
            except Exception:
                continue  # format non décodable : on ignore l'image
            entry = by_hash.setdefault(hashlib.sha1(png).hexdigest(), {"png": png, "pages": []})
            if page_no not in entry["pages"]:
                entry["pages"].append(page_no)
    return [f for f in by_hash.values() if len(f["pages"]) < settings.VISION_REPEAT_LIMIT]


def _scanned_pages(doc: fitz.Document) -> List[Dict]:
    """Pages sans couche texte (scan), rendues en PNG."""
    return [
        {"png": page.get_pixmap(dpi=150).tobytes("png"), "pages": [page_no]}
        for page_no, page in enumerate(doc)
        if len(page.get_text().strip()) < settings.VISION_OCR_MIN_CHARS
    ]


def pdf_visual_documents(pdf_path: str) -> List[Document]:
    """Documents texte décrivant les figures et les pages scannées d'un PDF."""
    with fitz.open(pdf_path) as doc:
        jobs = [("ocr", p, PAGE_OCR_PROMPT) for p in _scanned_pages(doc)]
        jobs += [("figure", f, FIGURE_PROMPT) for f in _pdf_figures(doc)]

    name, out = os.path.basename(pdf_path), []
    if jobs:
        print(f"🖼️  {name} : {len(jobs)} image(s) à décrire par {settings.VISION_MODEL} (jusqu'à ~1 min chacune la 1re fois)")
    for i, (kind, item, prompt) in enumerate(jobs, 1):
        print(f"   ... image {i}/{len(jobs)} (page {item['pages'][0] + 1})", flush=True)
        try:
            text = describe_cached(kind, item["png"], prompt)
        except VisionUnavailable as e:
            warn_unavailable(name, e)
            break
        if text is None:
            continue
        page = item["pages"][0]  # citée à sa première apparition
        prefix = "Figure" if kind == "figure" else "Page scannée"
        out.append(Document(page_content=f"{prefix} (page {page + 1}) : {text}",
                            metadata={"page": page, "content_type": kind}))
    if jobs:
        print(f"🖼️  {name} : {len(out)} figure(s)/page(s) scannée(s) indexée(s) sur {len(jobs)} candidate(s)")
    return out


# --- DOCX ------------------------------------------------------------------------------------

def docx_visual_documents(docx_path: str) -> List[Document]:
    """Documents texte décrivant les images intégrées à un .docx (sans numéro de page)."""
    from PIL import Image

    name, out, candidates = os.path.basename(docx_path), [], 0
    with zipfile.ZipFile(docx_path) as z:
        media = sorted(n for n in z.namelist() if n.startswith("word/media/"))
        for member in media:
            try:
                img = Image.open(io.BytesIO(z.read(member)))
                if min(img.size) < settings.VISION_MIN_PX:
                    continue
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="PNG")  # EMF/WMF non lisibles -> ignorés
            except Exception:
                continue
            candidates += 1
            try:
                text = describe_cached("figure", buf.getvalue())
            except VisionUnavailable as e:
                warn_unavailable(name, e)
                break
            if text:
                out.append(Document(page_content=f"Figure : {text}", metadata={"content_type": "figure"}))
    if candidates:
        print(f"🖼️  {name} : {len(out)} figure(s) indexée(s) sur {candidates} candidate(s)")
    return out
