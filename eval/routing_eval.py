"""Étape 6 : exactitude du routeur sur eval/routing_gold.jsonl (règles seules, aucun appel LLM).

    python -m eval.routing_eval

La qualité de la réponse en mode auto se mesure ensuite avec : python -m eval.evaluate --mode auto --compare base
"""
import argparse
import os
from collections import Counter

from backend.rag.router import route
from eval.common import EVAL_DIR, load_jsonl, utf8_stdout

TARGET = 0.85


def main() -> int:
    utf8_stdout()
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--gold", default=os.path.join(EVAL_DIR, "routing_gold.jsonl"))
    args = parser.parse_args()

    items = load_jsonl(args.gold)
    confusion = Counter()
    ok = 0
    print(f"{'id':4} {'attendu':7} {'routé':7} règle")
    for it in items:
        d = route(it["question"])
        good = d["mode"] == it["route"]
        ok += good
        confusion[(it["route"], d["mode"])] += 1
        ents = f" entités={d['entities']}" if d["entities"] else ""
        print(f"{it['id']:4} {it['route']:7} {d['mode']:7} {'✅' if good else '❌'} {d['rule']}{ents}")

    rate = ok / len(items)
    print("\nMatrice de confusion (attendu -> routé) :")
    for (exp, got), n in sorted(confusion.items()):
        print(f"  {exp:7} -> {got:7} : {n}")
    print(f"\nExactitude du routeur : {ok}/{len(items)} = {rate:.0%} (objectif ≥ {TARGET:.0%})")
    print("✅ ROUTEUR CONFORME" if rate >= TARGET else "❌ ROUTEUR À AMÉLIORER")
    return 0 if rate >= TARGET else 1


if __name__ == "__main__":
    raise SystemExit(main())
