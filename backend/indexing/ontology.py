"""Ontologie du graphe : la liste FERMÉE des types d'entités et des relations autorisés.

Tout ce que le LLM propose en dehors de cette liste est rejeté (et compté), pour que
le graphe reste cohérent et interrogeable. Voir docs/03_ontology.md.
"""
import re
import unicodedata
from typing import Dict, Optional, Tuple

# type -> définition (montrée au LLM)
ENTITY_TYPES: Dict[str, str] = {
    "Concept": "notion théorique (neurone artificiel, fonction d'activation, cube OLAP, dimension, mesure)",
    "Modele": "architecture ou modèle de réseau (perceptron, MLP, CNN, RNN, LSTM, GRU)",
    "Operation": "opération ou traitement (roll-up, drill-down, slice, dice, pivot, convolution, pooling, ReLU)",
    "Outil": "logiciel, framework, langage ou instruction (TensorFlow, PyTorch, Keras, PostgreSQL, SQL, ROLLUP, CASE WHEN)",
    "Personne": "personne nommée (auteur, enseignant)",
    "Organisation": "entreprise, école ou institution (Google, Meta, ENSAM)",
    "Regle": "règle d'organisation du module (note éliminatoire, barème, coefficient, surveillance)",
    "Evenement": "événement daté (examen, jury, rendu de projet)",
}

# relation -> (définition, exemple)
RELATIONS: Dict[str, Tuple[str, str]] = {
    "est_un": ("X est une sorte de Y", "LSTM est_un RNN"),
    "partie_de": ("X est un composant de Y", "couche de pooling partie_de CNN"),
    "utilise": ("X se sert de Y", "MLP utilise ReLU"),
    "produit": ("X a pour résultat Y", "roll-up produit vision synthétique"),
    "inverse_de": ("X fait l'opération contraire de Y", "drill-down inverse_de roll-up"),
    "implemente": ("l'outil X réalise l'opération Y", "ROLLUP implemente roll-up"),
    "developpe_par": ("X a été créé par Y", "PyTorch developpe_par Meta"),
    "applique_a": ("X s'applique à Y", "slice applique_a dimension"),
    "auteur_de": ("la personne X a écrit Y", "Mustapha Hain auteur_de cours data warehouse"),
    "concerne": ("la règle ou l'événement X porte sur Y", "note éliminatoire concerne examen final"),
}

# synonymes fréquents renvoyés par le LLM -> relation de l'ontologie
RELATION_ALIASES: Dict[str, str] = {
    "est un": "est_un", "est une": "est_un", "est un type de": "est_un", "est une forme de": "est_un",
    "est un exemple de": "est_un", "sorte de": "est_un", "type de": "est_un",
    "fait partie de": "partie_de", "composant de": "partie_de", "est compose de": "partie_de",
    "utilise": "utilise", "fait appel a": "utilise", "emploie": "utilise", "se sert de": "utilise",
    "produit": "produit", "genere": "produit", "donne": "produit",
    "inverse de": "inverse_de", "oppose de": "inverse_de", "contraire de": "inverse_de",
    "implemente": "implemente", "realise": "implemente", "permet de faire": "implemente",
    "developpe par": "developpe_par", "cree par": "developpe_par", "est developpe par": "developpe_par",
    "s'applique a": "applique_a", "applique a": "applique_a", "porte sur": "applique_a",
    "auteur de": "auteur_de", "a ecrit": "auteur_de", "ecrit": "auteur_de",
    "concerne": "concerne",
}

TYPE_ALIASES: Dict[str, str] = {
    "concept": "Concept", "concepts": "Concept", "notion": "Concept",
    "modele": "Modele", "architecture": "Modele", "reseau": "Modele",
    "operation": "Operation", "methode": "Operation", "fonction": "Operation", "traitement": "Operation",
    "outil": "Outil", "framework": "Outil", "langage": "Outil", "logiciel": "Outil",
    "instruction": "Outil", "mot cle sql": "Outil", "bibliotheque": "Outil",
    "personne": "Personne", "personnes": "Personne", "auteur": "Personne",
    "organisation": "Organisation", "entreprise": "Organisation", "ecole": "Organisation",
    "regle": "Regle", "evenement": "Evenement",
}

MAX_ENTITY_WORDS = 6  # au-delà, c'est une phrase, pas une entité

# mots seuls trop génériques pour être une entité utile (forme normalisée : minuscules, sans accents)
GENERIC_WORDS = {
    "passer", "automatiquement", "total", "detail", "details", "donnees", "donnee", "image", "images",
    "resultat", "resultats", "action", "operation", "operations", "exemple", "syntaxe", "valeur",
    "valeurs", "niveau", "niveaux", "point", "vue", "methode", "processus", "systeme", "modele",
    "information", "informations", "analyse", "fonction", "entree", "sortie", "ligne", "colonne",
    "table", "sum", "select", "from", "where", "and", "or", "x", "y", "w", "1", "2",
}


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower().strip()


def canonical_relation(label: str) -> Optional[str]:
    """Relation de l'ontologie correspondant au libellé du LLM, ou None (lien rejeté)."""
    key = re.sub(r"[\s_]+", " ", _ascii(str(label))).strip()
    if key.replace(" ", "_") in RELATIONS:
        return key.replace(" ", "_")
    return RELATION_ALIASES.get(key)


def canonical_type(label: str) -> Optional[str]:
    """Type de l'ontologie, ou None si le type proposé est inconnu."""
    raw = str(label or "").strip()
    if raw in ENTITY_TYPES:
        return raw
    return TYPE_ALIASES.get(_ascii(raw))


def prompt_spec() -> str:
    """Texte de l'ontologie inséré dans le prompt d'extraction."""
    types = "\n".join(f"- {t} : {d}" for t, d in ENTITY_TYPES.items())
    rels = "\n".join(f"- {r} : {d} (ex. {ex})" for r, (d, ex) in RELATIONS.items())
    return f"TYPES D'ENTITÉS AUTORISÉS :\n{types}\n\nRELATIONS AUTORISÉES :\n{rels}"
