# 00 — État des lieux (audit)

Date : 2026-11-28. Méthode de référence : `simple-assistant` (lab1 → lab6, capstone).
Cet audit ne modifie aucun fichier : il décrit ce qui existe, ce qui manque et où intervenir.

## 1. Inventaire constaté (mesuré, pas supposé)

| Élément | Valeur réelle |
|---|---|
| Corpus (`data/pdfs/`) | 2 PDF : `Part 5 - AI - Deep Learning - Pr YOUSSFI.pdf` (97 pages, slides) et `cours.pdf` (12 pages, PostgreSQL / analyse OLAP) |
| `documents.db` | 112 chunks (100 + 12), longueur moyenne 228 caractères, **18 chunks de moins de 50 caractères** (slides presque vides : « ANN », titres) |
| ChromaDB (`rag_docs`) | 112 embeddings : cohérent avec `documents.db` |
| Graphe (`graph_db/graph.json`) | 99 nœuds, 104 arêtes, **6 nœuds isolés**, **43 libellés de relation différents** (`est`, `utilise`, `FROM`, `est égal à`…), types surtout `concept` (72/99). **Construit uniquement sur `cours.pdf`** (12 chunk_id sur 112) : le cours Deep Learning n'y est pas |
| Ollama local (`127.0.0.1:11434`) | lancé ; modèles présents : `llama3.1`, `nomic-embed-text`, `llama3.2`, `qwen3:1.7b`, `qwen3:4b` |
| `.env` | ⚠️ `OLLAMA_BASE_URL=https://…trycloudflare.com` : les appels LLM et embeddings **partent vers un tunnel Colab**, pas vers Ollama local |
| Dossiers `docs/`, `eval/` | n'existent pas |
| Tests / évaluation | aucun |
| Git | restructuration en cours **non commitée** (renommages `backend/app` → `backend/…`, nouveaux dossiers `indexing/`, `llm/`, `storage/`) |

## 2. Étape par étape

### Étape 1 — Cahier des charges et gold set

| Existe | Manque | Fichiers |
|---|---|---|
| Le README décrit l'architecture et les fonctions | Carte des connaissances (criticité, rareté, vulnérabilité, fréquence) ; périmètre d'ingestion et exclusions ; contrat FR-01…FR-04 / KPI-01 ; gold set (aucune question de référence) | à créer : `docs/01_spec.md`, `eval/gold.jsonl`, `eval/gold_extended.jsonl` |

Remarque : le corpus ne contient **aucun document naturellement « restreint »**. Pour FR-03, il faudra
désigner un document (ou en ajouter un) avec `role: staff`. **Décision à prendre (voir §4).**

### Étape 2 — Ingestion et graphe fiables (lab1)

| Existe | Manque | Fichiers |
|---|---|---|
| Chargement PDF/TXT/MD/DOCX ([loaders.py](../backend/ingestion/loaders.py)) ; métadonnées `source`, `page`, `file_type` ; `chunk_id` stable (SHA-1 de source+page+texte, [chunking.py](../backend/ingestion/chunking.py)) ; dédoublonnage ([pipeline.py](../backend/ingestion/pipeline.py)) | Métadonnées `role`, `topic`, `reviewed` : un PDF n'a pas d'en-tête comme les notes `.md` de la référence, il faut un **fichier manifeste** (ex. `data/manifest.csv`) | `backend/ingestion/loaders.py`, `pipeline.py` |
| Extraction LLM entités/relations ; chaque nœud et arête garde ses `chunk_ids` ([graph_index.py](../backend/indexing/graph_index.py)) | **Pas d'ontologie** : le prompt d'extraction est libre ([prompts.py](../backend/llm/prompts.py) `GRAPH_EXTRACTION_PROMPT`), d'où 43 relations et des types incohérents | à créer : `docs/03_ontology.md` ; modifier `prompts.py`, `graph_index.py` |
| `normalize()` : minuscules, sans accents, espaces | Pas de rejet des liens hors ontologie ; normalisation incomplète : supprime les apostrophes (`techniques danalyse`), ne fusionne pas les variantes (`analyse olap` / `processus danalyse olap`), garde les articles (`une vision plus detaillee`) | `graph_index.py` |
| `stats()` : nœuds, arêtes | Script de contrôle : orphelins, liens rejetés, traçabilité chunk_id → documents.db | à créer : `eval/check_graph.py` |

### Étape 3 — Chunking et index mesurés (lab2)

| Existe | Manque | Fichiers |
|---|---|---|
| `CHUNK_SIZE=800`, `CHUNK_OVERLAP=150` configurables dans `.env` | Aucune mesure : pas de Recall@k, pas de comparaison de tailles. Les slides font en moyenne 228 caractères, donc **un chunk ≈ une page** : 800 ne découpe presque rien, et la comparaison doit le montrer | à créer : `eval/retrieval_eval.py` (index Chroma temporaires dans un dossier séparé, sans toucher `chroma_db/`) |

### Étape 4 — Chaîne RAG robuste (lab3)

| Existe | Manque | Fichiers |
|---|---|---|
| Recherche vecteurs (Chroma) et graphe ; mode `hybrid` | **Pas de BM25** | à créer : `backend/rag/bm25.py` (sur les chunks de `documents.db`) |
| Fusion hybride = alternance round-robin (`_merge`) | Fusion **RRF** des trois classements | `backend/rag/retrieval.py` |
| Reranking LLM optionnel ([reranker.py](../backend/rag/reranker.py)) | Le reranker renvoie **un ordre, pas un score** : impossible d'y appliquer un seuil. Il faut un score de pertinence (score LLM 0–10, ou similarité cosinus question/chunk via `nomic-embed-text`) | `reranker.py` |
| Le prompt demande de dire « Je ne trouve pas… » | Seuil **FLOOR** : abstention **sans appeler le LLM** ; calibrage `try_floors` | `backend/rag/pipeline.py`, `config.py` ; à créer : `eval/try_floors.py` |
| Prompt « uniquement le contexte » | Citation obligatoire au format `[fichier p.X]` ; aujourd'hui la mémoire de conversation est **mélangée au contexte**, ce qui permet au modèle de répondre à partir de l'historique plutôt que des documents | `prompts.py`, `pipeline.py` |
| `/debug/retrieve` : candidats et top | Scores (vecteur, BM25, graphe, RRF, rerank) et décision FLOOR | `backend/api/routes.py` |

Point technique : les numéros de page de PyMuPDF commencent à **0**. Une citation « p.0 » est trompeuse :
il faut afficher `page + 1`, en gardant la valeur stockée pour ne pas casser les `chunk_id` existants.

### Étape 5 — Évaluation et régression (lab4)

| Existe | Manque | Fichiers |
|---|---|---|
| `answer_question()` réutilisable ; `/debug/retrieve` | Tout : les trois vérifications (retrieval, decision, content), la fidélité, `--save/--compare/--rewrite/--mode`, le verdict KPI-01 | à créer : `eval/evaluate.py` |

Attention : `answer_question()` écrit dans `conversations.db` et lit l'historique. L'évaluation doit
utiliser **un `session_id` neuf par question**, sinon les questions se contaminent entre elles.

### Étape 6 — Routeur (lab5)

| Existe | Manque | Fichiers |
|---|---|---|
| Choix manuel du mode (API + barre latérale Streamlit) ; `RETRIEVAL_MODE` par défaut | Routeur par règles, mode `auto`, fallback vers l'autre source puis abstention, `eval/routing_gold.jsonl` | à créer : `backend/rag/router.py`, `eval/routing_eval.py` ; modifier `routes.py` (`Mode` + `auto`), `frontend_streamlit.py` (option auto) |

Remarque : avec un corpus de cours, les questions « qui » sont rares. Le graphe servira surtout
aux questions « quel lien entre X et Y », « quels sont les types de… ». Le routage devra en tenir compte.

### Étape 7 — Sécurité et accès (lab6)

| Existe | Manque | Fichiers |
|---|---|---|
| Rien | Rôles dans `/chat` ; filtre `where={"role": …}` **dans** la requête Chroma ; filtre dans BM25 et dans le graphe (nœuds dont tous les chunk_id sont interdits) ; rôle inconnu = refus | `vector_index.py`, `bm25.py`, `graph_index.py`, `retrieval.py`, `routes.py` |
| `/sources/{chunk_id}` renvoie n'importe quel chunk | Vérification du rôle | `backend/api/sources.py` |
| Rien | Contrôle à l'ingestion (prompt injection) → `data/quarantine/` | `backend/ingestion/` (nouveau module `gate.py`) |
| — | ⚠️ **Sortie réseau constatée** : le `.env` pointe vers un tunnel Cloudflare. FR-03 et le principe « tout en local » ne peuvent être respectés tant que ce n'est pas corrigé. Il faut aussi un contrôle automatique : `OLLAMA_BASE_URL` doit être `localhost`/`127.0.0.1` | `.env` (votre décision), contrôle dans `eval/` |

Point technique : les métadonnées `role` déjà indexées dans Chroma **n'existent pas**. Le filtre exigera
une ré-ingestion complète (`--reset`). Elle ne casse rien, mais elle reconstruit l'index.

### Étape 8 — Grille finale (capstone)

| Existe | Manque | Fichiers |
|---|---|---|
| Rien | Vérification de FR-01…FR-04 et KPI-01 en exécutant les évaluations ; intervalle de Wilson ; `--today` pour FR-02 | à créer : `eval/capstone.py` |

FR-02 (fraîcheur) exige aussi une **purge par document** : aujourd'hui, la seule purge possible est
`--reset` (tout effacer). Mettre à jour un PDF laisse les anciens chunks dans `documents.db`, Chroma et
le graphe (`INSERT OR REPLACE` sur un `chunk_id` qui a changé). Il faut une fonction
`purge_source(source)` dans les trois stockages.

### Étape 9 — Documentation

| Existe | Manque | Fichiers |
|---|---|---|
| README complet (installation, architecture, utilisation) | Tableau étape → fichier → commande → résultat ; `run_eval.sh` | `README.md`, à créer : `run_eval.sh` |

## 3. Risques identifiés

1. **Tunnel Colab dans `.env`** : les résultats d'évaluation dépendraient d'un serveur distant
   (probablement expiré) et les données sortent de la machine.
2. **Graphe partiel** (1 document sur 2) : toute mesure du mode `graph` ou `hybrid` sur des questions
   Deep Learning échouera tant que le graphe n'est pas reconstruit avec l'ontologie (environ 112 appels LLM, lent).
3. **Pages vides** (18 chunks très courts) : ils polluent les résultats vecteurs. À mesurer à l'étape 3.
4. **Pas de score de rerank** : le FLOOR demande de changer la forme du reranker, sans retirer l'ancien comportement.
5. **Changements non commités** : un commit avant de commencer permettrait de revenir en arrière proprement.

## 4. Décisions nécessaires avant l'étape 1

| # | Question | Ma recommandation |
|---|---|---|
| D1 | Où tourne Ollama ? | **Décidé (2026-11-28) : Ollama sur GPU Colab**, URL du tunnel dans `OLLAMA_BASE_URL` (`.env`). Conséquence pour l'étape 7 : le contrôle de sortie réseau vérifiera que **tous** les appels vont vers l'unique hôte `OLLAMA_BASE_URL` (aucun autre service), et la grille signalera honnêtement que cet hôte est externe à la machine |
| D2 | Quel document est restreint (`role: staff`) pour FR-03 ? | **Décidé : un document interne fictif en `staff`** ; les deux cours restent en `all` |
| D3 | Où mettre `role/topic/reviewed` pour des PDF ? | **Décidé : `data/manifest.csv`** (`source,role,topic,reviewed`). Un document absent du manifeste reçoit `staff` (refus par défaut) |
| D4 | Score pour le FLOOR | **Décidé : similarité cosinus question/chunk (`nomic-embed-text`)**. Le rerank LLM reste en option pour l'ordre, pas pour l'abstention |
| D5 | Commiter l'état actuel avant de commencer ? | **Fait** : branche `refonte-methode`, commit `cbaa086` (restructuration existante) |
