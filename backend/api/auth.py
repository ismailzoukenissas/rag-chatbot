"""Identification : le serveur déduit le rôle (guest ou staff) de la clé envoyée.

Règle : le rôle n'est JAMAIS déclaré par l'utilisateur dans la requête.
    - pas d'en-tête Authorization       -> guest (peut poser toutes ses questions)
    - Authorization: Bearer <bonne clé> -> staff
    - clé fausse ou mal formée          -> 401 (pas de bascule silencieuse en guest)

La clé staff est STAFF_API_KEY dans .env. Vide = aucun accès staff possible.
"""
import hmac
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException

from backend.access import GUEST, STAFF
from backend.config import settings


def role_from_header(authorization: Optional[str]) -> str:
    if not authorization:
        return GUEST
    scheme, _, key = authorization.partition(" ")
    if scheme.lower() != "bearer" or not key.strip():
        raise HTTPException(status_code=401, detail="En-tête Authorization invalide (attendu : Bearer <clé>).")
    expected = settings.STAFF_API_KEY
    # compare_digest : comparaison en temps constant (pas de fuite de la clé par le temps de réponse)
    if expected and hmac.compare_digest(key.strip().encode(), expected.encode()):
        return STAFF
    raise HTTPException(status_code=401, detail="Clé d'accès invalide.")


def get_role(authorization: Optional[str] = Header(default=None)) -> str:
    """Dépendance FastAPI : à ajouter à chaque route qui touche aux documents."""
    return role_from_header(authorization)


def require_staff(role: str = Depends(get_role)) -> str:
    if role != STAFF:
        raise HTTPException(status_code=403, detail="Réservé au rôle staff.")
    return role


router = APIRouter(tags=["auth"])


@router.get("/whoami")
def whoami(role: str = Depends(get_role)):
    """Permet à l'interface de vérifier une clé et d'afficher le rôle connecté."""
    return {"role": role}
