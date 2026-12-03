"""Audio et vidéo -> texte indexable.

    - audio : transcrit par Whisper (faster-whisper, en local), puis regroupé en passages d'environ
      CHUNK_SIZE caractères. Chaque passage garde son horodatage de début : il est cité
      [cours.mp3 12:30] au lieu d'un numéro de page.
    - vidéo : sa bande son est transcrite de la même façon ; si VISION_ENABLED, une image toutes les
      VIDEO_FRAME_EVERY secondes est aussi décrite par le modèle de vision (diapo, tableau, schéma
      montrés à l'écran). Les images quasi identiques à la précédente et les images décoratives
      (visage de l'intervenant...) sont écartées.

Les transcriptions sont mises en cache (TRANSCRIPT_CACHE), indexées par l'empreinte du fichier :
Whisper est lent sur CPU, une ré-ingestion ne retranscrit pas.
Pas besoin de ffmpeg : faster-whisper décode l'audio et la vidéo avec PyAV.
"""
import hashlib
import io
import json
import os
from typing import Dict, List, Optional

from langchain_core.documents import Document

from backend.config import settings

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus"}
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}

_whisper_model = None


class MissingDependency(RuntimeError):
    """Une bibliothèque optionnelle n'est pas installée."""


def format_ts(seconds: float) -> str:
    """75 -> '1:15' ; 3725 -> '1:02:05'."""
    s = int(seconds)
    h, m, s = s // 3600, s % 3600 // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_cache() -> Dict[str, list]:
    try:
        with open(settings.TRANSCRIPT_CACHE, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(cache: Dict[str, list]) -> None:
    os.makedirs(os.path.dirname(settings.TRANSCRIPT_CACHE) or ".", exist_ok=True)
    with open(settings.TRANSCRIPT_CACHE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)


def _whisper():
    global _whisper_model
    if _whisper_model is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise MissingDependency("audio/vidéo : installez faster-whisper (pip install faster-whisper)") from e
        print(f"🎙️  Chargement de Whisper « {settings.WHISPER_MODEL} » (1re fois : téléchargement)...")
        _whisper_model = WhisperModel(settings.WHISPER_MODEL, device=settings.WHISPER_DEVICE,
                                      compute_type=settings.WHISPER_COMPUTE_TYPE)
    return _whisper_model


def transcribe(path: str) -> List[list]:
    """Segments [début_s, fin_s, texte] de la piste audio (cache d'abord)."""
    cache = _load_cache()
    key = f"{settings.WHISPER_MODEL}:{hashlib.sha1(settings.WHISPER_PROMPT.encode()).hexdigest()[:8]}:{_file_hash(path)}"
    if key in cache:
        return cache[key]
    name = os.path.basename(path)
    segments, info = _whisper().transcribe(path, language=settings.WHISPER_LANGUAGE or None, vad_filter=True,
                                           initial_prompt=settings.WHISPER_PROMPT or None)
    print(f"🎙️  Transcription de {name} ({format_ts(info.duration)}, langue {info.language})...")
    out, step = [], 10
    for s in segments:  # Whisper transcrit au fil de la boucle : on affiche l'avancement
        if s.text.strip():
            out.append([round(s.start, 1), round(s.end, 1), s.text.strip()])
        done = int(100 * s.end / max(info.duration, 1))
        if done >= step:
            print(f"   ... {min(done, 100)} % ({format_ts(s.end)} / {format_ts(info.duration)})", flush=True)
            step = (done // 10 + 1) * 10
    cache[key] = out
    _save_cache(cache)
    return out


def _passages(segments: List[list]) -> List[Dict]:
    """Regroupe les segments Whisper en passages d'environ CHUNK_SIZE caractères (un chunk chacun)."""
    target = max(200, settings.CHUNK_SIZE - 60)  # place pour le préfixe « Transcription (12:30) : »
    passages, current = [], None
    for start, _end, text in segments:
        if current is None:
            current = {"start": start, "text": text}
        elif len(current["text"]) + len(text) + 1 > target:
            passages.append(current)
            current = {"start": start, "text": text}
        else:
            current["text"] += " " + text
    if current:
        passages.append(current)
    return passages


def _video_frames(path: str) -> List[Document]:
    """Images de la vidéo, une toutes les VIDEO_FRAME_EVERY s, décrites par le modèle de vision."""
    import av
    from PIL import ImageChops, ImageStat

    from backend.ingestion.figures import VisionUnavailable, describe_cached, warn_unavailable

    name, out, previous, candidates = os.path.basename(path), [], None, 0
    with av.open(path) as container:
        if not container.streams.video:
            return []
        stream = container.streams.video[0]
        duration = container.duration / 1_000_000 if container.duration else float(stream.duration * stream.time_base)
        for t in range(0, int(duration), settings.VIDEO_FRAME_EVERY):
            try:
                container.seek(int(t * 1_000_000))  # arrive sur l'image clé PRÉCÉDENTE...
                frame = next(f for f in container.decode(video=0)  # ... on avance jusqu'à l'instant t
                             if f.time is None or f.time >= t - 0.05)
            except Exception:  # fin de flux ou image illisible
                continue
            img = frame.to_image().convert("RGB")
            thumb = img.convert("L").resize((32, 18))
            if previous is not None and ImageStat.Stat(ImageChops.difference(thumb, previous)).mean[0] < settings.VIDEO_FRAME_DIFF:
                continue  # même plan que l'image précédente gardée
            previous = thumb
            img.thumbnail((1280, 1280))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            candidates += 1
            try:
                text = describe_cached("frame", buf.getvalue())
            except VisionUnavailable as e:
                warn_unavailable(name, e)
                break
            if text:
                ts = format_ts(t)
                out.append(Document(page_content=f"Image de la vidéo ({ts}) : {text}",
                                    metadata={"start_s": t, "timestamp": ts, "content_type": "frame"}))
    print(f"🎞️  {name} : {len(out)} image(s) indexée(s) sur {candidates} plan(s) différent(s)")
    return out


def media_documents(path: str) -> List[Document]:
    """Documents texte (transcription horodatée, + images si vidéo) d'un fichier audio ou vidéo."""
    ext = os.path.splitext(path)[1].lower()
    docs = [
        Document(page_content=f"Transcription ({format_ts(p['start'])}) : {p['text']}",
                 metadata={"start_s": int(p["start"]), "timestamp": format_ts(p["start"]), "content_type": "transcript"})
        for p in _passages(transcribe(path))
    ]
    print(f"🎙️  {os.path.basename(path)} : {len(docs)} passage(s) transcrit(s)")
    if ext in VIDEO_EXTENSIONS and settings.VISION_ENABLED:
        docs += _video_frames(path)
    return docs
