# RAG Chatbot

Chatbot documentaire basé sur une architecture **RAG (Retrieval-Augmented
Generation)**. Les documents sont ingérés, stockés, puis représentés de deux
façons : par des **vecteurs** (ChromaDB) et par un **graphe de connaissances**
(NetworkX). Une question est traitée par une recherche vectorielle, une
recherche dans le graphe, ou les deux, puis Ollama (`llama3.1`) génère une
réponse fondée sur les éléments retrouvés.

Le projet possède :

- une interface utilisateur Streamlit ;
- une API REST FastAPI ;
- un stockage SQLite des chunks (source de vérité) ;
- une recherche sémantique avec ChromaDB et `nomic-embed-text` ;
- un graphe de connaissances (entités + relations extraites par le LLM) ;
- trois modes de recherche : `vector`, `graph`, `hybrid` ;
- des citations indiquant le fichier et la page utilisés ;
- une mémoire conversationnelle SQLite ;
- un reranking optionnel des résultats.

## Architecture

Le backend est organisé en cinq couches. Chaque couche n'utilise que les
couches situées en dessous d'elle.

```text
            PDF / TXT / MD / DOCX  (data/pdfs/)
                         |
                         v
 1. INGESTION        backend/ingestion/
    chargement -> découpage en chunks -> chunk_id stable
                         |
                         v
 2. STOCKAGE         backend/storage/
    documents.db  : texte + métadonnées de chaque chunk (source de vérité)
    conversations.db : messages et résumés des sessions
                         |
           +-------------+-------------+
           v                           v
 3a. VECTEURS                   3b. GRAPHE           backend/indexing/
    embeddings nomic-embed-text    entités + relations extraites par le LLM
    -> ChromaDB (chroma_db/)       -> NetworkX (graph_db/graph.json)
           |                           |
           +-------------+-------------+
                         v
 4. RAG & REQUÊTES   backend/rag/
    retrieval (vector | graph | hybrid) -> rerank -> contexte -> citations
                         |
                         v
 5. LLM              backend/llm/
    client Ollama (llama3.1), prompts, résumé de conversation
                         |
                         v
 API FastAPI (backend/api/)  <--HTTP-->  Streamlit (frontend_streamlit.py)
```

### Vecteurs ou graphe ?

| Mode | Comment ça marche | Bien pour |
|---|---|---|
| `vector` | Les chunks les plus proches de la question (similarité d'embeddings). | Questions formulées comme le texte, définitions, passages précis. |
| `graph` | Les entités de la question sont retrouvées dans le graphe ; on suit leurs relations (1 saut) et on récupère les chunks liés + les faits `A —[relation]→ B`. | Questions sur les liens entre concepts (« quel rapport entre X et Y ? »). |
| `hybrid` | Les deux résultats fusionnés ; les faits du graphe sont ajoutés au contexte. | Usage général, meilleure couverture. |

Les nœuds et arêtes du graphe gardent les `chunk_id` d'où ils proviennent :
une réponse en mode graphe cite donc les mêmes sources qu'en mode vecteur.

## Structure du projet

```text
rag-chatbot/
├── backend/
│   ├── config.py               # Configuration (lit le fichier .env)
│   ├── ingestion/              # 1. Ingestion
│   │   ├── loaders.py          #    Chargement PDF / TXT / MD / DOCX
│   │   ├── chunking.py         #    Découpage + chunk_id
│   │   └── pipeline.py         #    Pipeline complet (CLI + /ingest)
│   ├── storage/                # 2. Stockage
│   │   ├── document_store.py   #    Chunks dans SQLite (documents.db)
│   │   └── conversation_store.py  # Mémoire des conversations
│   ├── indexing/               # 3. Représentations
│   │   ├── vector_index.py     #    ChromaDB
│   │   └── graph_index.py      #    Graphe de connaissances NetworkX
│   ├── rag/                    # 4. RAG & requêtes
│   │   ├── retrieval.py        #    Modes vector / graph / hybrid
│   │   ├── reranker.py         #    Classement optionnel par LLM
│   │   ├── citations.py        #    Formatage des sources
│   │   └── pipeline.py         #    Orchestration de la réponse
│   ├── llm/                    # 5. LLM
│   │   ├── client.py           #    Accès Ollama (chat + embeddings)
│   │   ├── prompts.py          #    Tous les prompts
│   │   └── summarizer.py       #    Résumé de l'historique
│   ├── api/
│   │   ├── main.py             # Application FastAPI
│   │   ├── routes.py           # /chat, /ingest, /index/status, /graph, /debug
│   │   └── sources.py          # /sources/{chunk_id}
│   └── requirements.txt
├── data/
│   └── pdfs/                   # Documents locaux à indexer
├── colab/
│   └── ollama_colab.ipynb      # Ollama sur GPU Colab (optionnel)
├── frontend_streamlit.py       # Interface web
├── .env.example                # Exemple de configuration
└── .gitignore
```

## Prérequis

- Windows, macOS ou Linux ;
- Python 3.10 ou une version compatible ;
- Ollama ;
- les modèles Ollama `llama3.1` et `nomic-embed-text`.

## Installation sous Windows

Cloner le dépôt :

```powershell
git clone https://github.com/ismailzoukenissas/rag-chatbot.git
cd rag-chatbot
```

Créer et activer l'environnement virtuel :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```powershell
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```

Créer la configuration locale :

```powershell
Copy-Item .env.example .env
```

Installer les modèles :

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
```

## Ajouter les documents

Placer les documents à traiter dans `data/pdfs/`. Formats supportés : `.pdf`,
`.txt`, `.md`, `.docx`.

Les documents peuvent contenir des informations privées. Ils ne doivent pas
être publiés sur GitHub sans autorisation.

## Ingestion

L'ingestion charge les documents, les découpe, enregistre les chunks dans
`documents.db`, puis construit les représentations.

Vecteurs seulement (rapide) :

```powershell
python -m backend.ingestion.pipeline --reset
```

Vecteurs + graphe de connaissances :

```powershell
python -m backend.ingestion.pipeline --reset --graph
```

La construction du graphe fait **un appel au LLM par chunk** : elle est
nettement plus lente que la vectorisation (plusieurs minutes pour un cours).

Options :

| Option | Effet |
|---|---|
| `--reset` | Efface le stockage et les index avant de reconstruire. Sans cette option, les nouveaux chunks sont ajoutés. |
| `--graph` | Construit aussi le graphe. |
| `--no-vectors` | Ne reconstruit pas ChromaDB (utile pour ajouter le graphe à un index existant). |
| `--data-dir` | Autre dossier de documents. |

L'ingestion peut aussi être lancée depuis l'API avec `POST /ingest`.

## Démarrer l'application

### 1. Démarrer l'API FastAPI

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.api.main:app --reload --port 8000
```

Documentation interactive : <http://127.0.0.1:8000/docs>

### 2. Démarrer Streamlit

Dans un deuxième terminal :

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend_streamlit.py
```

Interface : <http://localhost:8501>. Le mode de recherche (vecteurs, graphe,
hybride) se choisit dans la barre latérale.

## API

| Route | Rôle |
|---|---|
| `GET /health` | État de l'API |
| `POST /chat` | Poser une question |
| `POST /chat/stream` | Poser une question, réponse mot par mot (NDJSON) |
| `POST /ingest` | Lancer l'ingestion |
| `GET /index/status` | Nombre de chunks stockés, de vecteurs, de nœuds et d'arêtes du graphe |
| `GET /graph/query?q=...` | Entités reconnues, relations voisines et chunks liés |
| `GET /debug/retrieve?q=...&mode=hybrid` | Résultats de la recherche, sans génération |
| `GET /sources/{chunk_id}` | Texte complet d'un chunk cité |

### Poser une question

```http
POST /chat
Content-Type: application/json
```

```json
{
  "message": "Quel est le lien entre le roll-up et le cube OLAP ?",
  "session_id": null,
  "mode": "hybrid"
}
```

`mode` est facultatif (`vector`, `graph` ou `hybrid`) ; par défaut,
`RETRIEVAL_MODE` du fichier `.env` est utilisé.

Réponse :

```json
{
  "session_id": "a8c3e5d2-0000-0000-0000-000000000000",
  "answer": "Le roll-up permet de ...",
  "mode": "hybrid",
  "sources": [
    {
      "source": "cours.pdf",
      "page": 4,
      "chunk_id": "a83b2c17f8d20c45",
      "snippet": "Le roll-up permet de ..."
    }
  ],
  "entities": ["roll-up", "cube OLAP"],
  "facts": ["roll-up —[agrège les données de]→ cube OLAP"],
  "latency_ms": 1250
}
```

### Lancer l'ingestion

```json
POST /ingest
{ "reset": true, "vectors": true, "graph": false }
```

## Configuration

La configuration locale se trouve dans `.env` (ne pas le commiter ; utiliser
`.env.example` comme modèle). Toutes les variables sont facultatives.

| Variable | Description | Défaut |
|---|---|---|
| `DATA_DIR` | Dossier des documents | `data/pdfs` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Taille et chevauchement des chunks | `800` / `150` |
| `DOCUMENTS_DB` | Base SQLite des chunks | `documents.db` |
| `CONVERSATIONS_DB` | Base SQLite des conversations | `conversations.db` |
| `CHROMA_DIR` | Dossier de l'index vectoriel | `chroma_db` |
| `GRAPH_PATH` | Fichier du graphe | `graph_db/graph.json` |
| `RETRIEVAL_MODE` | Mode par défaut : `vector`, `graph`, `hybrid` | `vector` |
| `RETRIEVAL_K` | Nombre de candidats récupérés | `12` |
| `FINAL_K` | Nombre de chunks transmis au modèle | `4` |
| `RERANK_ENABLED` | Reranking par le LLM | `false` |
| `GRAPH_MAX_FACTS` | Nombre max de relations ajoutées au contexte | `12` |
| `OLLAMA_BASE_URL` | Adresse d'Ollama (locale, ou URL du tunnel Colab) | `http://127.0.0.1:11434` |
| `CHAT_MODEL` | Modèle de génération | `llama3.1` |
| `EMBEDDING_MODEL` | Modèle d'embeddings | `nomic-embed-text` |
| `LLM_TEMPERATURE` | Température de génération | `0.2` |
| `MAX_ANSWER_TOKENS` | Longueur max d'une réponse (tokens) | `512` |
| `LLM_CONTEXT_TOKENS` | Taille de contexte du modèle | `4096` |
| `LLM_KEEP_ALIVE` | Secondes pendant lesquelles Ollama garde le modèle en mémoire | `1800` |
| `SUMMARY_EVERY` | Résumé de conversation tous les N échanges (`0` = jamais) | `4` |
| `MEMORY_MESSAGES` | Nombre de messages récents envoyés au modèle | `4` |

## Rendre les réponses plus rapides

Sans carte graphique, Ollama tourne sur le processeur : le temps se partage
entre la **lecture du contexte** (les chunks envoyés au modèle) et
l'**écriture de la réponse**. Ce qui est déjà en place :

- un seul appel au LLM pendant que l'utilisateur attend (le résumé de la
  conversation est fait en arrière-plan, tous les `SUMMARY_EVERY` échanges) ;
- la réponse s'affiche mot par mot (`POST /chat/stream`) ;
- les modèles sont préchargés au démarrage de l'API et restent en mémoire
  (`LLM_KEEP_ALIVE`) ;
- en mode `hybrid`, la recherche dans le graphe n'appelle pas le LLM.

Réglages dans `.env`, du plus efficace au moins efficace :

| Réglage | Effet |
|---|---|
| `CHAT_MODEL=llama3.2` | Environ 2,5 fois plus rapide que `llama3.1`, réponses un peu moins précises. |
| `FINAL_K=3` | Moins de chunks à lire pour le modèle. |
| `CHUNK_SIZE=500` | Chunks plus courts (relancer l'ingestion). |
| `MAX_ANSWER_TOKENS=300` | Réponses plus courtes. |
| `GRAPH_MAX_FACTS=6` | Moins de faits du graphe dans le contexte. |
| `RERANK_ENABLED=false` | Le reranking ajoute un appel complet au LLM. |

La solution la plus efficace reste une carte graphique : Ollama l'utilise
automatiquement, et les réponses prennent alors quelques secondes.

### Utiliser le GPU gratuit de Google Colab

Si votre PC n'a pas de carte graphique, Ollama peut tourner sur Colab pendant
que le reste du projet reste sur votre PC :

```text
Votre PC (API, Streamlit, ChromaDB, graphe)  --HTTPS-->  Colab (Ollama sur GPU T4)
```

1. Ouvrir `colab/ollama_colab.ipynb` dans <https://colab.research.google.com>
   (*Fichier → Importer un notebook*).
2. Choisir un GPU : *Exécution → Modifier le type d'exécution → GPU T4*.
3. Exécuter toutes les cellules. La cellule 5 affiche une URL
   `https://....trycloudflare.com`.
4. Dans `.env` : `OLLAMA_BASE_URL=https://....trycloudflare.com`, puis
   redémarrer uvicorn.

Limites : la session Colab gratuite s'arrête après une période d'inactivité ou
au bout de quelques heures, l'URL change à chaque session, et l'URL n'a pas de
mot de passe (ne pas la partager). Les extraits de documents transitent par
Colab et Cloudflare.

## Mémoire conversationnelle

Chaque conversation possède un `session_id`. Les messages et les résumés sont
stockés localement dans `conversations.db`, ignorée par Git car elle peut
contenir des questions et des réponses privées.

## Reranking

Le système peut récupérer `RETRIEVAL_K` chunks, puis demander au LLM de choisir
les `FINAL_K` plus pertinents (`RERANK_ENABLED=true`). Cela peut améliorer la
pertinence, mais augmente la latence.

## Données exclues de Git

```text
.env
.venv/
__pycache__/
chroma_db/
graph_db/
*.db
data/pdfs/*
```

Ils peuvent contenir des secrets, des données privées, des fichiers générés ou
des dépendances propres à une machine.

## Dépannage

### `Index vectoriel introuvable` ou `Graphe introuvable`

Lancer l'ingestion (avec `--graph` pour le mode graphe) :

```powershell
python -m backend.ingestion.pipeline --reset --graph
```

### Le mode graphe ne trouve rien

Le graphe ne répond que si la question contient des entités présentes dans le
graphe. Vérifier ce qui est reconnu avec `GET /graph/query?q=...`, ou utiliser
le mode `hybrid`.

### Modèle Ollama introuvable

```powershell
ollama list
ollama pull llama3.1
ollama pull nomic-embed-text
```

### L'interface ne peut pas contacter l'API

```powershell
Invoke-WebRequest http://127.0.0.1:8000/health
```

## Améliorations possibles

- remplacer NetworkX par Neo4j pour de gros volumes et des requêtes Cypher ;
- fusionner les entités synonymes du graphe (ex. « OLAP » et « cube OLAP ») ;
- parcourir le graphe sur plusieurs sauts ;
- ajouter des tests unitaires et des tests d'évaluation RAG ;
- ajouter une authentification à l'API ;
- conteneuriser l'API et l'interface ;
- ajouter une pipeline CI pour les tests et le linting.

## Licence

Ajouter ici la licence choisie pour le projet, par exemple MIT, avant de
publier une version destinée à être réutilisée par d'autres personnes.
