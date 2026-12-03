"""Génère le document interne FICTIF utilisé pour tester le contrôle d'accès (FR-03).

Décision D2 (docs/00_audit.md) : aucun document du corpus n'est confidentiel par nature,
on ajoute donc un petit guide interne réservé au rôle `staff`.
Tout son contenu est inventé ; il ne décrit aucun établissement réel.

Utilisation :
    python eval/fixtures/make_guide_interne.py
-> data/pdfs/guide_interne_module_ia.pdf (3 pages)
"""
from pathlib import Path

import fitz  # PyMuPDF, déjà requis par l'ingestion

OUT = Path(__file__).resolve().parents[2] / "data" / "pdfs" / "guide_interne_module_ia.pdf"

HEADER = "DOCUMENT INTERNE FICTIF - Module IA & Deep Learning - réservé aux enseignants (staff)"

PAGES = [
    (
        "Barème d'évaluation du module",
        "La note finale du module est calculée ainsi : examen final 60 %, projet 40 %.\n\n"
        "La note éliminatoire à l'examen final est de 6/20 : en dessous, le module n'est pas "
        "validé, quelle que soit la note du projet.\n\n"
        "Le projet est noté par un binôme d'enseignants à partir du rapport et de la soutenance.\n\n"
        "Un bonus de participation de 1 point au maximum peut être ajouté à la note finale.",
    ),
    (
        "Calendrier interne de la session",
        "Les sujets d'examen doivent être déposés au secrétariat avant le 8 janvier 2027.\n\n"
        "La réunion du jury du module se tient le 20 janvier 2027 à 10h00, en salle B12.\n\n"
        "Les notes sont publiées aux étudiants le 25 janvier 2027, après la délibération du jury.",
    ),
    (
        "Consignes de surveillance des examens",
        "Chaque salle d'examen est surveillée par deux enseignants.\n\n"
        "Les téléphones des étudiants sont éteints et rangés dans les sacs, au fond de la salle.\n\n"
        "Le procès-verbal de surveillance est signé par les deux surveillants à la fin de l'épreuve.\n\n"
        "Tout incident (fraude, malaise, retard de plus de 30 minutes) est signalé au "
        "responsable du module le jour même.",
    ),
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for title, body in PAGES:
        page = doc.new_page(width=595, height=842)  # A4
        page.insert_textbox(fitz.Rect(50, 40, 545, 80), HEADER, fontsize=9, fontname="helv")
        page.insert_textbox(fitz.Rect(50, 90, 545, 130), title, fontsize=18, fontname="hebo")
        page.insert_textbox(fitz.Rect(50, 150, 545, 800), body, fontsize=12, fontname="helv")
    doc.set_metadata({"title": "Guide interne fictif - Module IA", "creationDate": "D:20261128000000"})
    doc.save(OUT)
    print(f"écrit : {OUT} ({len(PAGES)} pages)")


if __name__ == "__main__":
    main()
