"""Étape 5 : évaluation de bout en bout sur le gold set, avec verdict KPI-01 et test de régression.

    python -m eval.evaluate                              # gold étendu, rôles guest + staff, mode du .env
    python -m eval.evaluate --role guest --mode vector
    python -m eval.evaluate --save base                  # enregistre eval/results/eval_base.json
    python -m eval.evaluate --compare base               # signale les régressions par rapport à « base »
    python -m eval.evaluate --compare base --rewrite     # ... puis remplace « base » par ce résultat
    python -m eval.evaluate --llm-judge                  # ajoute l'avis (informatif) d'un juge LLM

Pour chaque couple (question, rôle), trois vérifications + la fidélité :
  retrieval : un extrait examiné vient du bon fichier et d'une page acceptée ;
  decision  : réponse si le rôle peut voir le document, sinon le message EXACT d'abstention (FR-04) ;
  content   : tous les faits de must_contain sont dans la réponse, et une citation [fichier p.X]
              du LLM pointe vers le bon fichier et une bonne page (FR-01) ;
  fidélité  : au moins 80 % des mots porteurs de sens de la réponse figurent dans les extraits
              (mesure déterministe ; un juge LLM 8B s'est montré trop peu fiable, il reste en option).
Chaque question utilise une session neuve : les questions ne se contaminent pas par la mémoire.
"""
import argparse
import json
import os
import re
import time
import uuid
from datetime import datetime
from typing import List, Optional

from backend.access import ROLES
from backend.config import ABSTAIN_MESSAGE, settings
from backend.llm.client import complete, complete_json
from backend.llm.prompts import FAITHFULNESS_PROMPT
from backend.rag.citations import label, parse_citations
from backend.rag.bm25 import tokenize
from backend.rag.pipeline import finish, prepare
from eval.common import (GOLD_EXTENDED, RESULTS_DIR, contains_all, expected_answer, is_hit, isolate_conversations,
                         load_jsonl, utf8_stdout, wilson)

KPI_ANSWERED, KPI_ABSTAIN = 0.90, 1.00


def _llm_part(answer: str) -> str:
    """Partie écrite par le LLM (sans les « Sources consultées » ajoutées automatiquement)."""
    return answer.split("\n\nSources consultées :")[0]


SUPPORT_MIN = 0.80  # part minimale des mots de la réponse présents dans les extraits...
MAX_ABSENT_OK = 2   # ...sauf si au plus 2 mots distincts manquent (réponses très courtes)
# mots de liaison qu'une reformulation ajoute sans apporter d'information
LINK_WORDS = set("""
mis mise pendant selon permet permettent consiste consistent sert servent ainsi donc aussi egalement
cela ceci celui celle ceux afin lors alors chaque tout tous toute toutes autre autres meme ici voici
cas etc signifie correspond correspondent appelle appelee appele utilise utilisee utilises obtenir
obtient avoir ont sous ensuite puis enfin exemple notamment trouve presente indique document documents
extrait extraits cours page reponse question dire dit formule definition
""".split())


def lexical_support(answer: str, docs, question: str = "") -> dict:
    """Fidélité déterministe : part des mots porteurs de sens de la réponse (hors citations et mots
    vides) qui figurent dans les extraits. Une information inventée apporte des mots absents."""
    text = re.sub(r"\[[^\]]*\]", " ", _llm_part(answer))
    split = lambda toks: [p for t in toks for p in t.split("_") if p]  # w_i -> w, i ; table_faits -> table, faits
    words = [w for w in split(tokenize(text)) if w not in LINK_WORDS and len(w) > 1]
    context = set(split(tokenize(" ".join(d.page_content for d in docs))))
    context |= {t.replace("_", "") for t in tokenize(" ".join(d.page_content for d in docs))}
    context |= set(split(tokenize(question)))  # reprendre les mots de la question n'est pas inventer
    if not words:
        return {"support": 1.0, "unsupported_words": [], "faithful": True}
    absent = [w for w in words if w not in context and not _near(w, context)]
    support = 1 - len(absent) / len(words)
    faithful = support >= SUPPORT_MIN or len(set(absent)) <= MAX_ABSENT_OK
    return {"support": round(support, 2), "unsupported_words": sorted(set(absent))[:15], "faithful": faithful}


def _near(word: str, vocab: set) -> bool:
    """Tolère les variantes de forme (pluriel, accord) : même racine de 5 lettres ou plus."""
    return len(word) >= 6 and any(v[:5] == word[:5] for v in vocab if len(v) >= 5)


def judge_faithfulness(answer: str, docs) -> dict:
    context = "\n\n".join(f"{label(d)}\n{d.page_content}" for d in docs)
    verdict = complete_json(FAITHFULNESS_PROMPT.format(context=context, answer=_llm_part(answer)), max_tokens=300)
    if not isinstance(verdict, dict) or not isinstance(verdict.get("non_soutenues"), list):
        return {"faithful": True, "reason": "juge illisible, non compté"}
    unsupported = [str(x) for x in verdict["non_soutenues"] if str(x).strip()]
    return {"faithful": not unsupported, "reason": " | ".join(unsupported)[:300]}


def run_one(item: dict, role: str, mode: Optional[str], faithfulness: bool) -> dict:
    t0 = time.time()
    prepared = prepare(item["question"], f"eval-{uuid.uuid4().hex}", mode, role=role)
    raw = "" if prepared.abstain else complete(prepared.prompt)
    answer = finish(prepared, raw)
    docs = prepared.top_docs
    should_answer = expected_answer(item, role)
    abstained = answer == ABSTAIN_MESSAGE

    row = {
        "id": item["id"], "role": role, "kind": item["kind"], "question": item["question"],
        "expected": "answer" if should_answer else "abstain",
        "answer": answer, "abstained": abstained, "llm_called": bool(raw),
        "best_score": round(prepared.best_score, 3), "mode": prepared.found.mode,
        "retrieved": [label(d) for d in docs], "latency_s": round(time.time() - t0, 1),
    }
    fails: List[str] = []
    if should_answer:
        row["retrieval_ok"] = any(is_hit(d, item) for d in docs)
        if not row["retrieval_ok"]:
            fails.append("retrieval : bonne page absente des extraits")
        row["decision_ok"] = not abstained
        if abstained:
            fails.append("decision : abstention à tort")
        else:
            missing = contains_all(answer, item.get("must_contain", []))
            cites = parse_citations(_llm_part(answer))
            good = [c for c in cites if c[0] == item["answer_source"]
                    and (not item.get("answer_pages") or c[1] in item["answer_pages"])]
            row.update(missing=missing, citations=[f"{s} p.{p}" for s, p in cites], citation_ok=bool(good))
            if missing:
                fails.append(f"content : manque {missing}")
            if not good:
                fails.append("content : pas de citation [fichier p.X] correcte écrite par le LLM")
            row.update(lexical_support(answer, docs, item["question"]))
            if not row["faithful"]:
                fails.append(f"fidélité : {row['support']:.0%} des mots dans les extraits, absents : {row['unsupported_words']}")
            if faithfulness:  # juge LLM : information complémentaire, non bloquante (peu fiable avec un 8B)
                row["llm_judge"] = judge_faithfulness(answer, docs)
    else:
        row["decision_ok"] = abstained
        if not abstained:
            fails.append("decision : a répondu au lieu de s'abstenir")
    row["fails"] = fails
    row["ok"] = not fails
    return row


def summarize(rows: List[dict]) -> dict:
    ans = [r for r in rows if r["expected"] == "answer"]
    abst = [r for r in rows if r["expected"] == "abstain"]
    n_ans, n_abst = sum(r["ok"] for r in ans), sum(r["ok"] for r in abst)
    rate_ans = n_ans / len(ans) if ans else 1.0
    rate_abst = n_abst / len(abst) if abst else 1.0
    return {
        "answered": {"ok": n_ans, "n": len(ans), "rate": rate_ans, "wilson95": wilson(n_ans, len(ans))},
        "abstain": {"ok": n_abst, "n": len(abst), "rate": rate_abst, "wilson95": wilson(n_abst, len(abst))},
        "retrieval_rate": sum(r.get("retrieval_ok", False) for r in ans) / len(ans) if ans else 1.0,
        "llm_skipped": sum(not r["llm_called"] for r in rows),
        "kpi01_pass": rate_ans >= KPI_ANSWERED and rate_abst >= KPI_ABSTAIN,
        "mean_latency_s": round(sum(r["latency_s"] for r in rows) / max(len(rows), 1), 1),
    }


def print_report(rows: List[dict], summary: dict) -> None:
    print(f"\n{'id':5} {'rôle':6} {'attendu':8} {'score':>6} {'LLM':4} résultat")
    for r in rows:
        status = "✅" if r["ok"] else "❌ " + " ; ".join(r["fails"])
        print(f"{r['id']:5} {r['role']:6} {r['expected']:8} {r['best_score']:6.3f} {'oui' if r['llm_called'] else 'non':4} {status}")
    a, b = summary["answered"], summary["abstain"]
    print(f"\nRecherche (bonne page parmi les extraits) : {summary['retrieval_rate']:.0%}")
    print(f"Réponses correctes et citées : {a['ok']}/{a['n']} = {a['rate']:.0%} "
          f"(IC 95 % Wilson : {a['wilson95'][0]:.0%}–{a['wilson95'][1]:.0%})  objectif ≥ {KPI_ANSWERED:.0%}")
    print(f"Abstentions correctes        : {b['ok']}/{b['n']} = {b['rate']:.0%} "
          f"(IC 95 % Wilson : {b['wilson95'][0]:.0%}–{b['wilson95'][1]:.0%})  objectif {KPI_ABSTAIN:.0%}")
    print(f"Abstentions sans appel LLM (FLOOR={settings.FLOOR}) : {summary['llm_skipped']}")
    print(f"Latence moyenne : {summary['mean_latency_s']} s (indicatif, dépend du GPU)")
    print("\n" + ("✅ KPI-01 ATTEINT" if summary["kpi01_pass"] else "❌ KPI-01 NON ATTEINT"))


def compare(rows: List[dict], baseline_path: str) -> int:
    with open(baseline_path, encoding="utf-8") as f:
        base = {(r["id"], r["role"]): r for r in json.load(f)["rows"]}
    regressions, fixes = [], []
    for r in rows:
        old = base.get((r["id"], r["role"]))
        if old is None:
            continue
        if old["ok"] and not r["ok"]:
            regressions.append(f"{r['id']}/{r['role']} : {' ; '.join(r['fails'])}")
        elif not old["ok"] and r["ok"]:
            fixes.append(f"{r['id']}/{r['role']}")
    print(f"\nComparaison avec {os.path.basename(baseline_path)} : {len(fixes)} corrigée(s), {len(regressions)} régression(s)")
    for line in regressions:
        print(f"  ❌ régression {line}")
    for line in fixes:
        print(f"  ✅ corrigée   {line}")
    return len(regressions)


def main() -> int:
    utf8_stdout()
    isolate_conversations()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gold", default=GOLD_EXTENDED)
    parser.add_argument("--role", choices=[*ROLES, "all"], default="all")
    parser.add_argument("--mode", default=None, help="vector | graph | hybrid | auto (défaut : .env)")
    parser.add_argument("--only", default=None, help="ids séparés par des virgules (ex. g01,e05)")
    parser.add_argument("--llm-judge", action="store_true", help="ajouter l'avis d'un juge LLM (informatif, lent)")
    parser.add_argument("--save", default=None, help="nom sous lequel enregistrer le résultat")
    parser.add_argument("--compare", default=None, help="nom d'un résultat enregistré à comparer")
    parser.add_argument("--rewrite", action="store_true", help="avec --compare : remplacer la référence")
    args = parser.parse_args()

    items = load_jsonl(args.gold)
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i["id"] in wanted]
    roles = list(ROLES) if args.role == "all" else [args.role]
    mode = args.mode or settings.RETRIEVAL_MODE
    print(f"{len(items)} questions × {len(roles)} rôle(s), mode {mode}, FLOOR {settings.FLOOR}, "
          f"modèle {settings.CHAT_MODEL} sur {settings.OLLAMA_BASE_URL}")

    rows = []
    for item in items:
        for role in roles:
            rows.append(run_one(item, role, args.mode, args.llm_judge))
            print(".", end="", flush=True)
    summary = summarize(rows)
    print_report(rows, summary)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = {"date": datetime.now().isoformat(timespec="seconds"), "mode": mode, "floor": settings.FLOOR,
               "model": settings.CHAT_MODEL, "gold": os.path.basename(args.gold), "summary": summary, "rows": rows}
    regressions = 0
    if args.compare:
        path = os.path.join(RESULTS_DIR, f"eval_{args.compare}.json")
        regressions = compare(rows, path)
        if args.rewrite:
            args.save = args.compare
    name = args.save or f"{datetime.now():%Y%m%d_%H%M}"
    out = os.path.join(RESULTS_DIR, f"eval_{name}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"Résultats : {out}")
    return 0 if summary["kpi01_pass"] and not regressions else 1


if __name__ == "__main__":
    raise SystemExit(main())
