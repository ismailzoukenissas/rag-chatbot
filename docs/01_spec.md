# 01 — Carte des connaissances et cahier des charges

Méthode : `simple-assistant`, Session 2 / TD1, appliquée au corpus réel de ce projet.
Décisions de cadrage : voir [00_audit.md](00_audit.md) §4 (D1 à D5).

## 1. Carte des connaissances critiques

Chaque domaine est noté sur les trois axes de criticité (d'après les Critical Knowledge Factors
d'Ermine, Aubertin et Boughzala), plus un axe de priorisation :

- **Criticité** : gravité si la connaissance manque au moment où on en a besoin (ex. : avant l'examen).
- **Rareté** : difficulté à la retrouver ailleurs (une seule personne la détient = élevée).
- **Vulnérabilité** : risque de la perdre ou qu'elle soit inexploitable (non documentée, enfermée dans des images).
- **Fréquence** : à quelle fréquence on la demande. Cet axe ne rend pas une connaissance critique, il dit ce qui rapporte en premier.

| Domaine | Document · pages | Criticité | Rareté | Vulnérabilité | Fréquence | Restreint ? | Dans le périmètre ? |
|---|---|---|---|---|---|---|---|
| Opérations OLAP : roll-up, drill-down, slice, dice, pivot | cours.pdf · p.2–12 | haute | basse | basse | haute | non | oui |
| Syntaxe SQL OLAP sous PostgreSQL (ROLLUP, CASE WHEN…) | cours.pdf · p.3–12 | haute | basse | basse | haute | non | oui |
| Organisation interne du module : barème, jury, surveillance | guide_interne_module_ia.pdf · p.1–3 (**fictif**) | haute | **haute** (seuls les enseignants l'ont) | moyenne | basse | **oui (staff)** | oui, filtré par rôle |
| Deep Learning (neurones, CNN, RNN, frameworks…) | **retiré du corpus le 2026-11-29** (fichier supprimé, purgé des 3 index) | — | — | — | — | — | **non** : l'assistant doit dire « je ne sais pas » |
| Ce qui n'est pas dans le corpus : `GROUP BY CUBE`, index PostgreSQL, schéma en étoile, culture générale | — | — | — | — | — | — | **non** : l'assistant doit dire « je ne sais pas » |

À retenir : le corpus est désormais centré sur l'analyse OLAP sous PostgreSQL (12 pages) et le guide
interne fictif (3 pages). Les tableaux de résultats du cours sont extraits comme une suite de valeurs
sans structure : l'assistant peut citer la syntaxe et les définitions, mais lit mal les tableaux.
**Attention : `cours.pdf` est daté `reviewed = 2025-12-31`** ; sans nouvelle relecture, il deviendra
périmé le 2027-01-01 (FR-02) et sera purgé : il faut mettre à jour sa date dans le manifeste.

## 2. Sources et périmètre d'ingestion

- **Ingéré** : les fichiers `.pdf`, `.txt`, `.md` et `.docx` de `data/pdfs/`, chacun décrit par une ligne de
  [data/manifest.csv](../data/manifest.csv) (`source, role, topic, reviewed`).
  - Un fichier absent du manifeste est ingéré avec `role: staff` (refus par défaut, décision D3).
- **Corpus actuel** : 2 documents, 15 chunks (le cours Deep Learning a été retiré le 2026-11-29).
  - `cours.pdf` (`all`) : Data Warehouse sous PostgreSQL, opérations OLAP
  - `guide_interne_module_ia.pdf` (`staff`, fictif, généré par [eval/fixtures/make_guide_interne.py](../eval/fixtures/make_guide_interne.py))
- **Exclu** :
  - l'historique des conversations (`conversations.db`) : la mémoire sert au dialogue, ce n'est **jamais** une source citable ;
  - le contenu des images et des schémas, **sauf** si `VISION_ENABLED=true` : chaque figure utile d'un PDF
    (et chaque page scannée) est alors décrite par `VISION_MODEL` et indexée comme un chunk citable de sa page
    ([backend/ingestion/figures.py](../backend/ingestion/figures.py)). Fonds de diapo, logos et cliparts sont écartés ;
  - le web et toute source externe ;
  - les documents en quarantaine (`data/quarantine/`, étape 7).
- **Salle d'attente** : `data/inbox/` (étape 7). Un nouveau document y passe le contrôle anti-injection avant d'entrer dans `data/pdfs/`.
- **Convention de page** : les pages sont citées **à partir de 1**, comme dans un lecteur PDF. En interne,
  PyMuPDF stocke la page à partir de 0. La conversion se fait à l'affichage, sans toucher aux `chunk_id`.

## 3. Le contrat (exigences fonctionnelles et KPI de valeur)

| Ligne | Le système doit… | Construit à | Vérifié par |
|---|---|---|---|
| **FR-01** | répondre à partir des documents approuvés et **citer fichier + page** dans chaque réponse (`[fichier p.X]`) ; la réponse doit être fidèle aux passages cités | étape 4 | `eval/evaluate.py`, `eval/capstone.py` |
| **FR-02** | dater chaque document (`reviewed`) ; un document non revu depuis plus de **365 jours** est périmé et **purgé** de `documents.db`, de ChromaDB **et** du graphe, donc introuvable | étapes 2 et 8 | `eval/capstone.py --today AAAA-MM-JJ` |
| **FR-03** | rendre les documents restreints accessibles aux seuls rôles autorisés, avec un **filtre appliqué dans la recherche** (Chroma `where`, BM25, graphe) et jamais après ; rôle inconnu = aucun accès ; `/sources/{chunk_id}` vérifie aussi le rôle | étape 7 | `eval/evaluate.py --role guest/staff`, `eval/capstone.py` |
| **FR-04** | s'abstenir quand la réponse n'est pas dans les documents, avec le message exact « **Je ne sais pas, ce n'est pas dans mes documents.** », **sans appeler le LLM** quand le score est sous le seuil FLOOR | étape 4 | `eval/evaluate.py`, `eval/capstone.py` |
| **KPI-01** | sur le gold set étendu : **≥ 90 %** de questions répondables correctement répondues **avec citation**, et **100 %** d'abstentions correctes | étape 5 | `eval/evaluate.py`, `eval/capstone.py` (avec intervalle de Wilson à 95 %) |

Rôles : `guest` voit les documents `all` ; `staff` voit `all` et `staff`.

Identification (décidée le 2026-11-28, option B) : le rôle est **déduit par le serveur** de l'en-tête
`Authorization: Bearer <clé>` ([backend/api/auth.py](../backend/api/auth.py)), jamais d'un champ de la requête :

- pas de clé → `guest` ;
- clé égale à `STAFF_API_KEY` (`.env`) → `staff` ;
- clé fausse ou mal formée → 401.

`/ingest` est réservé au staff. Un champ `"role": "staff"` glissé dans le corps de `/chat` est ignoré.

Une question sur un document que le rôle ne peut pas voir se juge **comme une question hors corpus** :
l'assistant doit répondre « Je ne sais pas ». Il ne doit pas répondre « accès refusé », qui révèle que
l'information existe.

Ce qui n'est **pas** un KPI : le nombre de questions par jour (indicateur de vanité), la latence. La
latence est mesurée et affichée, mais elle dépend surtout du GPU Colab (décision D1).

## 4. Le gold set

Deux fichiers JSONL, une question par ligne :

- [eval/gold.jsonl](../eval/gold.jsonl) : 10 questions de réglage.
- [eval/gold_extended.jsonl](../eval/gold_extended.jsonl) : 25 questions, soit les 10 précédentes plus 15 que le système **n'a pas servi à régler**.

| Champ | Sens |
|---|---|
| `id` | identifiant stable (sert à `--compare` lors des tests de régression) |
| `question` | la question, en français |
| `answer_source` | fichier attendu, ou `null` si l'assistant doit s'abstenir |
| `answer_pages` | pages acceptées (à partir de 1). Plusieurs pages quand le même fait est répété (ex. : pooling p.61 à 76) |
| `must_contain` | faits attendus dans la réponse. **Tous** les éléments doivent apparaître ; `a\|b` signifie « a ou b ». Comparaison sans casse ni accents |
| `kind` | `answerable`, `paraphrase`, `in-domain-absent` ou `out-of-domain` |
| `note` | pourquoi la question est là (piège, difficulté) |

Le rôle requis n'est pas recopié dans le gold set : il se déduit du manifeste (`answer_source` → `role`).
Changer le rôle d'un document dans le manifeste suffit donc à changer le résultat attendu.

Composition de `gold_extended.jsonl` :

| kind | Nombre | Dont `staff` |
|---|---|---|
| answerable | 13 | 4 |
| paraphrase | 5 | — |
| in-domain-absent | 3 | — |
| out-of-domain | 4 (dont 2 sur le Deep Learning retiré) | — |
| **Total** | **25** (18 à répondre, 7 abstentions) | 4 |

Pour un `guest`, les 4 questions `staff` deviennent des abstentions attendues : 14 réponses et 11 abstentions.
