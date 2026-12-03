"""Citations au format [fichier p.X] (FR-01), ou [fichier M:SS] pour un audio/une vidéo.

Les pages sont affichées à partir de 1, comme dans un lecteur PDF. PyMuPDF les stocke à partir
de 0 : la conversion se fait ici, à l'affichage, sans toucher aux chunk_id.
"""
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from langchain_core.documents import Document

from backend.config import ABSTAIN_MESSAGE

_CITATION = re.compile(r"\[([^\[\]]+?)(?:,?\s*p(?:age)?\.?\s*(\d+))?\]")


def display_page(doc: Document) -> Optional[int]:
    page = doc.metadata.get("page")
    try:
        page = int(page)
    except (TypeError, ValueError):
        return None
    return page + 1 if page >= 0 else None


_TIMESTAMP = re.compile(r"^(.+?\.\w+)[\s,@]+(?:à\s*)?(\d{1,2}(?::\d{2}){1,2})$")


def _canon_ts(ts: str) -> str:
    """'00:12:30' / '12:30' -> '12:30' ; '1:02:05' inchangé (même format que media.format_ts)."""
    secs = 0
    for part in ts.split(":"):
        secs = secs * 60 + int(part)
    h, m, s = secs // 3600, secs % 3600 // 60, secs % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def locator(doc: Document) -> Union[int, str, None]:
    """Où se trouve le chunk dans sa source : page affichée (PDF) ou horodatage (audio/vidéo)."""
    page = display_page(doc)
    if page:
        return page
    ts = doc.metadata.get("timestamp")
    return _canon_ts(ts) if ts else None


def label(doc: Document) -> str:
    """Étiquette de citation d'un chunk : [cours.pdf p.3], [cours.mp3 12:30] ou [notes.md]."""
    src, loc = doc.metadata.get("source", "?"), locator(doc)
    if isinstance(loc, int):
        return f"[{src} p.{loc}]"
    return f"[{src} {loc}]" if loc else f"[{src}]"


def _parse_one(name: str, page: str) -> Tuple[str, Union[int, str, None]]:
    """Contenu d'un crochet -> (fichier, page ou horodatage)."""
    name = name.strip()
    if page:
        return name, int(page)
    m = _TIMESTAMP.match(name)
    return (m.group(1), _canon_ts(m.group(2))) if m else (name, None)


def format_sources(docs: List[Document], max_snippet: int = 220) -> List[Dict[str, Any]]:
    """Liste des sources (fichier, page affichée, chunk_id, extrait), sans doublon."""
    sources, seen = [], set()
    for d in docs:
        key = d.metadata.get("chunk_id", "?")
        if key in seen:
            continue
        seen.add(key)
        text = " ".join(d.page_content.split())
        sources.append({
            "source": d.metadata.get("source", "?"),
            "page": display_page(d),
            "timestamp": d.metadata.get("timestamp"),
            "chunk_id": key,
            "citation": label(d),
            "snippet": text[:max_snippet] + ("..." if len(text) > max_snippet else ""),
        })
    return sources


def parse_citations(answer: str) -> List[Tuple[str, Union[int, str, None]]]:
    """[(fichier, page ou horodatage)] cités dans la réponse."""
    out = []
    for raw, page in _CITATION.findall(answer):
        name, loc = _parse_one(raw, page)
        if "." in name:  # un nom de fichier, pas un crochet quelconque
            out.append((name, loc))
    return out


def valid_citations(answer: str, docs: List[Document]) -> List[Tuple[str, Union[int, str, None]]]:
    """Citations de la réponse qui correspondent bien à un extrait fourni au LLM."""
    allowed = {(d.metadata.get("source"), locator(d)) for d in docs}
    return [c for c in parse_citations(answer) if c in allowed]


def is_abstention(answer: str) -> bool:
    low = answer.lower()
    return any(p in low for p in ("je ne sais pas", "pas dans mes documents", "je ne trouve pas"))


_PAREN_CITATION = re.compile(
    r"\(([^()\[\]]+?\.(?:pdf|md|txt|docx|mp3|wav|m4a|ogg|flac|opus|mp4|mkv|webm|mov|avi)"
    r"(?:,?\s*p(?:age)?\.?\s*\d+|[\s,@]+\d{1,2}(?::\d{2}){1,2})?)\)", re.IGNORECASE)


def _words(text: str) -> set:
    import unicodedata
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return {w for w in re.findall(r"[a-z0-9_]+", text) if len(w) > 2}


def align_citations(answer: str, docs: List[Document]) -> str:
    """Rend chaque citation vérifiable :
    - (cours.pdf p.3) -> [cours.pdf p.3] ;
    - une citation vers une page NON fournie est remplacée par l'extrait qui contient vraiment
      la phrase citée (meilleur recouvrement de mots), ou retirée si aucun extrait ne la contient."""
    answer = _PAREN_CITATION.sub(lambda m: f"[{m.group(1)}]", answer)
    allowed = {(d.metadata.get("source"), locator(d)) for d in docs}
    out, last = [], 0
    for m in _CITATION.finditer(answer):
        name, page = _parse_one(m.group(1), m.group(2))
        out.append(answer[last:m.start()])
        last = m.end()
        if "." not in name or (name, page) in allowed:
            out.append(m.group(0))
            continue
        sentence = re.split(r"[\n.;:]\s", answer[:m.start()].rstrip())[-1]
        target = _words(sentence)
        best, score = None, 0.0
        for d in docs:
            overlap = len(target & _words(d.page_content)) / max(len(target), 1)
            if overlap > score:
                best, score = d, overlap
        if best is not None and score >= 0.5:
            out.append(label(best))
    out.append(answer[last:])
    return "".join(out)


def finalize_answer(answer: str, docs: List[Document]) -> Tuple[str, bool]:
    """Normalise la réponse du LLM. Renvoie (réponse, abstention ?).
    - le LLM s'abstient -> message exact de FR-04 ;
    - aucune citation valide -> on ajoute les sources consultées, pour que la réponse reste vérifiable."""
    answer = align_citations(answer.strip(), docs)
    if not answer or (is_abstention(answer) and not valid_citations(answer, docs)):
        return ABSTAIN_MESSAGE, True
    if is_abstention(answer):
        # réponse mixte (« Je ne sais pas... » puis une information citée) : on garde l'information
        kept = [p for p in re.split(r"\n\s*\n", answer) if not (is_abstention(p) and not valid_citations(p, docs))]
        kept = [re.sub(r"^(cependant|toutefois|mais|néanmoins)\s*,?\s*", "", p.strip(), flags=re.I) for p in kept]
        answer = "\n\n".join(p for p in kept if p) or answer
    if not valid_citations(answer, docs):
        answer += "\n\nSources consultées : " + ", ".join(dict.fromkeys(label(d) for d in docs))
    return answer, False
