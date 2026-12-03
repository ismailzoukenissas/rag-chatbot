"""Étape 8 : grille finale. Vérifie chaque ligne du contrat (docs/01_spec.md §3) en exécutant les tests.

    python -m eval.capstone                         # tout (évaluation complète : ~10 min)
    python -m eval.capstone --results base          # réutilise eval/results/eval_base.json
    python -m eval.capstone --today 2027-01-15      # date simulée pour FR-02

FR-01  réponses citées [fichier p.X], citation correcte, réponse fidèle aux extraits
FR-02  un document non revu depuis plus de FRESHNESS_DAYS jours est purgé des 3 stockages et introuvable
       (testé sur une COPIE de documents.db, chroma_db et graph.json : les vrais index ne sont pas touchés)
FR-03  filtre de rôle dans la recherche, API protégée (python -m eval.security_eval)
FR-04  abstention avec le message exact ; sans appel LLM quand le score est sous FLOOR
KPI-01 ≥ 90 % de réponses correctes et citées, 100 % d'abstentions correctes (IC de Wilson à 95 %)
La grille est aussi écrite dans eval/results/capstone_<date>.md.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import date, datetime, timedelta

from backend.config import ABSTAIN_MESSAGE, settings
from eval.common import RESULTS_DIR, utf8_stdout

lines = []


def grid(code: str, ok: bool, detail: str) -> None:
    lines.append((code, ok, detail))
    print(f"{'✅' if ok else '❌'} {code:7} {detail}")


def run_module(module: str, *args: str, env: dict | None = None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", module, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8", **(env or {})})


# ----------------------------------------------------------------- FR-02 --
def fr02_worker(today: str) -> int:
    """Exécuté dans un sous-processus dont les variables d'environnement pointent vers des COPIES."""
    from backend.indexing import graph_index, vector_index
    from backend.ingestion.freshness import is_stale, parse_day, purge_stale
    from backend.rag.retrieval import retrieve
    from backend.storage import document_store

    day = parse_day(today)
    before = document_store.chunk_ids_by_source()
    meta = document_store.source_metadata()
    stale = sorted(s for s in before if is_stale(meta[s].get("reviewed"), day))
    purged = purge_stale(day)
    after = document_store.chunk_ids_by_source()
    out = {"today": today, "stale": stale, "purged": purged, "checks": {}}
    for src in stale:
        ids = before[src]
        g = graph_index.load_graph()
        in_graph = sum(1 for _, a in g.nodes(data=True) if set(a.get("chunk_ids", [])) & ids) if g else 0
        in_chroma = len(vector_index.embeddings_for(sorted(ids)))
        hits = [d for d in retrieve(f"{meta[src].get('topic', '')} {src}", "hybrid", 12, role="staff").docs
                if d.metadata.get("source") == src]
        out["checks"][src] = {"documents_db": len(after.get(src, ())), "chroma": in_chroma,
                              "graph_nodes": in_graph, "retrieved": len(hits)}
    out["fresh_kept"] = sorted(s for s in before if s not in stale and after.get(s))
    print("FR02_JSON=" + json.dumps(out, ensure_ascii=False))
    return 0


def check_fr02(today: str | None) -> None:
    from backend.ingestion.freshness import parse_day
    from backend.storage import document_store

    meta = document_store.source_metadata()
    if not today:  # par défaut : le lendemain du jour où le plus ancien document devient périmé
        oldest = min(parse_day(m.get("reviewed")) or date.today() for m in meta.values())
        today = (oldest + timedelta(days=settings.FRESHNESS_DAYS + 1)).isoformat()

    # Contrôle : à la date réelle, aucun document n'est périmé (sinon l'assistant tournerait sur un corpus purgé)
    from backend.ingestion.freshness import is_stale
    stale_now = [s for s, m in meta.items() if is_stale(m.get("reviewed"))]
    grid("FR-02", not stale_now, f"aujourd'hui ({date.today()}) : {len(stale_now)} document(s) périmé(s) {stale_now or ''}")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        shutil.copy(settings.DOCUMENTS_DB, os.path.join(tmp, "documents.db"))
        shutil.copytree(settings.CHROMA_DIR, os.path.join(tmp, "chroma_db"))
        os.makedirs(os.path.join(tmp, "graph_db"))
        if os.path.exists(settings.GRAPH_PATH):
            shutil.copy(settings.GRAPH_PATH, os.path.join(tmp, "graph_db", "graph.json"))
        env = {"DOCUMENTS_DB": os.path.join(tmp, "documents.db"), "CHROMA_DIR": os.path.join(tmp, "chroma_db"),
               "GRAPH_PATH": os.path.join(tmp, "graph_db", "graph.json")}
        proc = run_module("eval.capstone", "--fr02-worker", "--today", today, env=env)
    payload = next((l[len("FR02_JSON="):] for l in proc.stdout.splitlines() if l.startswith("FR02_JSON=")), None)
    if payload is None:
        grid("FR-02", False, f"test de purge impossible : {proc.stderr.strip()[-300:]}")
        return
    res = json.loads(payload)
    if not res["stale"]:
        grid("FR-02", False, f"à la date simulée {today}, aucun document n'est périmé : test sans effet")
        return
    for src, c in res["checks"].items():
        gone = not any(c.values())
        grid("FR-02", gone, f"date simulée {today} : « {src} » purgé -> documents.db {c['documents_db']}, "
                            f"Chroma {c['chroma']}, graphe {c['graph_nodes']} nœud(s), retrouvé {c['retrieved']} fois")
    grid("FR-02", bool(res["fresh_kept"]), f"documents encore valides conservés : {', '.join(res['fresh_kept'])}")


# ------------------------------------------------------- FR-01, 04, KPI --
def load_or_run_eval(name: str | None) -> dict:
    if name:
        with open(os.path.join(RESULTS_DIR, f"eval_{name}.json"), encoding="utf-8") as f:
            return json.load(f)
    stamp = f"capstone_{datetime.now():%Y%m%d_%H%M}"
    print("Évaluation complète en cours (gold étendu, guest + staff)...")
    run_module("eval.evaluate", "--save", stamp)
    with open(os.path.join(RESULTS_DIR, f"eval_{stamp}.json"), encoding="utf-8") as f:
        return json.load(f)


def check_eval(ev: dict) -> None:
    rows = ev["rows"]
    print(f"(évaluation du {ev['date']}, mode {ev['mode']}, FLOOR {ev['floor']}, modèle {ev['model']}, {len(rows)} couples)")
    answered = [r for r in rows if r["expected"] == "answer" and not r["abstained"]]
    cited = [r for r in answered if r.get("citation_ok")]
    faithful = [r for r in answered if r.get("faithful")]
    grid("FR-01", len(cited) == len(answered), f"citation [fichier p.X] correcte : {len(cited)}/{len(answered)} réponses données")
    grid("FR-01", len(faithful) == len(answered), f"réponse fidèle aux extraits : {len(faithful)}/{len(answered)}")

    abst = [r for r in rows if r["expected"] == "abstain"]
    exact = [r for r in abst if r["answer"] == ABSTAIN_MESSAGE]
    grid("FR-04", len(exact) == len(abst), f"message exact « {ABSTAIN_MESSAGE} » : {len(exact)}/{len(abst)}")
    below = [r for r in rows if r["best_score"] < ev["floor"]]
    no_llm = [r for r in below if not r["llm_called"]]
    grid("FR-04", len(no_llm) == len(below), f"sous FLOOR, aucun appel LLM : {len(no_llm)}/{len(below)} cas")

    s = ev["summary"]
    a, b = s["answered"], s["abstain"]
    grid("KPI-01", a["rate"] >= 0.90, f"réponses correctes et citées {a['ok']}/{a['n']} = {a['rate']:.0%} "
                                      f"(IC 95 % : {a['wilson95'][0]:.0%}–{a['wilson95'][1]:.0%}) ; objectif ≥ 90 %")
    grid("KPI-01", b["rate"] >= 1.0, f"abstentions correctes {b['ok']}/{b['n']} = {b['rate']:.0%} "
                                     f"(IC 95 % : {b['wilson95'][0]:.0%}–{b['wilson95'][1]:.0%}) ; objectif 100 %")
    fails = [f"{r['id']}/{r['role']} : {' ; '.join(r['fails'])}" for r in rows if not r["ok"]]
    for f in fails:
        print(f"         ↳ {f}")


def check_module(code: str, module: str, label: str) -> None:
    proc = run_module(module)
    tail = [l for l in proc.stdout.splitlines() if l.strip()][-1:] or [proc.stderr.strip()[-200:]]
    grid(code, proc.returncode == 0, f"{label} : {tail[0]}")


def main() -> int:
    utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=None, help="réutiliser eval/results/eval_<nom>.json")
    parser.add_argument("--today", default=None, help="date simulée AAAA-MM-JJ pour FR-02")
    parser.add_argument("--fr02-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fr02_worker:
        return fr02_worker(args.today)

    print("=== Grille finale ===\n")
    check_eval(load_or_run_eval(args.results))
    check_fr02(args.today)
    check_module("FR-03", "eval.security_eval", "tests de sécurité")
    check_module("Étape 2", "eval.check_graph", "graphe")
    check_module("Étape 6", "eval.routing_eval", "routeur")

    ok = all(l[1] for l in lines)
    print("\n" + ("✅ CONTRAT RESPECTÉ" if ok else f"❌ {sum(not l[1] for l in lines)} ligne(s) non respectée(s)"))

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"capstone_{datetime.now():%Y%m%d_%H%M}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Grille finale — {datetime.now():%Y-%m-%d %H:%M}\n\n| Ligne | Résultat | Détail |\n|---|---|---|\n")
        for code, good, detail in lines:
            f.write(f"| {code} | {'✅' if good else '❌'} | {detail.replace('|', '/')} |\n")
        f.write(f"\n**{'Contrat respecté' if ok else 'Contrat non respecté'}**\n")
    print(f"Grille : {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
