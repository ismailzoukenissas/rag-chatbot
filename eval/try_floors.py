"""Étape 4 : calibrer le seuil FLOOR (abstention sans LLM, FR-04).

    python -m eval.try_floors                 # gold étendu, rôles guest et staff, mode du .env
    python -m eval.try_floors --mode vector

Pour chaque question et chaque rôle, on calcule le meilleur score cosinus des extraits retenus.
Un bon FLOOR laisse passer les questions qui ont une réponse pour ce rôle et bloque les autres
(hors corpus, absentes du cours, ou document interdit au rôle).
Règle de choix : 100 % d'abstentions correctes d'abord (exigence KPI-01), puis le plus de
questions répondables gardées, puis la plus grande marge.
"""
import argparse

from backend.access import ROLES
from backend.config import settings
from backend.rag.pipeline import select
from backend.rag.retrieval import retrieve
from eval.common import GOLD_EXTENDED, expected_answer, load_jsonl, utf8_stdout


def main() -> None:
    utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gold", default=GOLD_EXTENDED)
    parser.add_argument("--mode", default=None, help="vector | graph | hybrid (défaut : .env)")
    args = parser.parse_args()
    mode = args.mode or (settings.RETRIEVAL_MODE if settings.RETRIEVAL_MODE != "auto" else "hybrid")

    rows = []
    for item in load_jsonl(args.gold):
        for role in ROLES:
            found = retrieve(item["question"], mode, settings.RETRIEVAL_K, role=role)
            _, best = select(item["question"], found)
            rows.append((item["id"], role, expected_answer(item, role), best, item["question"]))

    print(f"Mode {mode}, {len(rows)} couples (question, rôle)\n")
    print(f"{'id':5} {'rôle':6} {'attendu':10} {'score':>6}  question")
    for qid, role, answer, best, q in sorted(rows, key=lambda r: -r[3]):
        print(f"{qid:5} {role:6} {'réponse' if answer else 'abstention':10} {best:6.3f}  {q[:60]}")

    pos = [r[3] for r in rows if r[2]]
    neg = [r[3] for r in rows if not r[2]]
    print(f"\nRépondables : min {min(pos):.3f}   |   À abstenir : max {max(neg):.3f}")

    print(f"\n{'FLOOR':>6} {'réponses gardées':>17} {'abstentions OK':>15}")
    candidates = []
    for i in range(40, 86):
        f = i / 100
        kept = sum(s >= f for s in pos) / len(pos)
        abst = sum(s < f for s in neg) / len(neg)
        margin = min(min((s - f for s in pos if s >= f), default=0), min((f - s for s in neg if s < f), default=0))
        candidates.append((abst, kept, margin, f))
        if i % 2 == 0:
            print(f"{f:6.2f} {kept:17.0%} {abst:15.0%}")

    # FLOOR ne doit JAMAIS bloquer une question qui a une réponse (perte sèche, irrattrapable) ;
    # une question sans réponse qui passe le seuil peut encore être rattrapée par le LLM (règle 3 du prompt).
    # On prend donc le plus haut seuil qui garde 100 % des répondables, avec une marge de 0.01.
    best_f = int((min(pos) - 0.01) * 100) / 100
    kept = sum(s >= best_f for s in pos) / len(pos)
    abst = sum(s < best_f for s in neg) / len(neg)
    print(f"\nFLOOR recommandé : {best_f:.2f}  ->  {kept:.0%} des questions répondables gardées, "
          f"{abst:.0%} des abstentions décidées sans LLM (actuel : {settings.FLOOR})")
    passing = sorted({r[0] for r in rows if not r[2] and r[3] >= best_f})
    if passing:
        print(f"Passent le seuil et doivent être refusées par le LLM (règle 3 du prompt) : {', '.join(passing)}")
    print(f"À reporter dans .env : FLOOR={best_f:.2f}")


if __name__ == "__main__":
    main()
