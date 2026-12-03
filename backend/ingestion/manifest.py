"""Manifeste des documents : role, topic et reviewed pour chaque fichier (décision D3).

data/manifest.csv :
    source,role,topic,reviewed
    cours.pdf,all,olap-postgresql,2025-12-31

Un fichier absent du manifeste reçoit le rôle le plus restrictif (staff) : un oubli
ne peut jamais exposer un document aux invités.
"""
import csv
import os
from typing import Dict, Optional

from backend.access import RESTRICTIVE_DOC_ROLE
from backend.config import settings

FIELDS = ("role", "topic", "reviewed")


def load_manifest(path: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    path = path or settings.MANIFEST_PATH
    if not os.path.exists(path):
        print(f"⚠️  Manifeste introuvable ({path}) : tous les documents seront 'staff'.")
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["source"].strip(): {k: (row.get(k) or "").strip() for k in FIELDS}
            for row in csv.DictReader(f)
            if row.get("source", "").strip()
        }


def doc_metadata(source: str, manifest: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, str]:
    """Métadonnées d'accès d'un document. Absent du manifeste -> rôle restrictif."""
    manifest = load_manifest() if manifest is None else manifest
    entry = manifest.get(source)
    if entry is None:
        return {"role": RESTRICTIVE_DOC_ROLE, "topic": "non-classe", "reviewed": "", "in_manifest": False}
    return {
        "role": entry["role"] or RESTRICTIVE_DOC_ROLE,
        "topic": entry["topic"],
        "reviewed": entry["reviewed"],
        "in_manifest": True,
    }
