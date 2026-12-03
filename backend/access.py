"""Droits d'accès : quel rôle utilisateur peut lire quels documents (FR-03).

Chaque chunk porte la métadonnée `role` de son document (lue dans data/manifest.csv) :
    - "all"   : lisible par tout le monde
    - "staff" : réservé au personnel
Règles :
    - un rôle utilisateur inconnu ne voit RIEN (PermissionError) ;
    - un chunk sans rôle est traité comme "staff" (refus par défaut).
Le filtrage se fait DANS la recherche (Chroma `where`, graphe), jamais après.
"""
from typing import Optional, Tuple

GUEST, STAFF = "guest", "staff"
ROLES = (GUEST, STAFF)

# rôle utilisateur -> rôles de documents qu'il peut lire
DOC_ROLES_FOR = {
    GUEST: ("all",),
    STAFF: ("all", "staff"),
}

RESTRICTIVE_DOC_ROLE = "staff"  # rôle donné à un document absent du manifeste ou sans rôle


def allowed_doc_roles(role: str) -> Tuple[str, ...]:
    if role not in DOC_ROLES_FOR:
        raise PermissionError(f"Rôle inconnu : {role!r}. Accès refusé.")
    return DOC_ROLES_FOR[role]


def can_read(role: str, doc_role: Optional[str]) -> bool:
    return (doc_role or RESTRICTIVE_DOC_ROLE) in allowed_doc_roles(role)
