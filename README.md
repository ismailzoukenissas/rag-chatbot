# RAG Chatbot

Chatbot documentaire basé sur une architecture **RAG (Retrieval-Augmented
Generation)**. L'application charge des documents, les découpe en morceaux,
crée des embeddings, les indexe dans ChromaDB, puis utilise Ollama et
`llama3.1` pour générer des réponses fondées sur les documents retrouvés.

Le projet possède :

- une interface utilisateur Streamlit ;
- une API REST FastAPI ;
- une recherche sémantique avec ChromaDB ;
- des embeddings avec `nomic-embed-text` ;
- une génération locale avec Ollama ;
- des citations indiquant le fichier et la page utilisés ;
- une mémoire conversationnelle SQLite ;
- un reranking optionnel des résultats.

## Architecture

```text
Utilisateur
    |
    v
Streamlit (frontend_streamlit.py)
    |
    | HTTP POST /chat
    v
FastAPI (backend/api/)
    |
    v
Pipeline RAG (backend/rag/)
    |
    +--> Recherche vectorielle dans ChromaDB
    +--> Mémoire conversationnelle dans conversations.db
    +--> Prompt avec contexte documentaire
    +--> Ollama / llama3.1
    |
    v
Réponse + sources + latence
```

### Pipeline documentaire

```text
PDF / TXT / MD / DOCX
        |
        v
Chargement (backend/ingestion/loaders.py)
        |
        v
Découpage en chunks
        |
        v
Embeddings nomic-embed-text
        |
        v
Index vectoriel ChromaDB
```

## Structure du projet

```text
rag-chatbot/
├── backend/
│   ├── api/
│   │   ├── main.py          # Création de l'application FastAPI
│   │   ├── routes.py        # Routes /chat, /health et debug
│   │   └── sources.py       # Accès aux chunks cités
│   ├── app/
│   │   └── config.py        # Configuration de l'application
│   ├── ingestion/
│   │   ├── loaders.py       # Chargement des documents
│   │   ├── chunking.py      # Découpage et identifiants des chunks
│   │   └── index.py         # Création et chargement de ChromaDB
│   ├── rag/
│   │   ├── retriever.py     # Recherche vectorielle
│   │   ├── reranker.py      # Classement optionnel par LLM
│   │   ├── generate.py      # Orchestration de la réponse RAG
│   │   ├── prompts.py       # Prompts de génération
│   │   ├── citations.py     # Formatage des sources
│   │   ├── memory.py        # Mémoire des conversations
│   │   └── summarizer.py    # Résumé de l'historique
│   ├── requirements.txt
│   └── Dockerfile
├── data/
│   └── pdfs/                # Documents locaux à indexer
├── frontend_streamlit.py    # Interface web
├── ingest.py                # Ancien script d'ingestion PDF simple
├── app.py                   # Prototype Streamlit monolithique
├── .env.example             # Exemple de configuration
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

Vérifier qu'Ollama fonctionne :

```powershell
ollama list
```

## Ajouter les documents

Placer les documents à traiter dans :

```text
data/pdfs/
```

Formats supportés par le pipeline backend :

- `.pdf`
- `.txt`
- `.md`
- `.docx`

Les documents peuvent contenir des informations privées. Ils ne doivent pas
être publiés sur GitHub sans autorisation.

## Construire l'index vectoriel

L'index ChromaDB doit être créé avant le démarrage du chatbot. La logique
principale se trouve dans `backend.ingestion.index.rebuild_index`.

Depuis un terminal Python à la racine du projet :

```powershell
python -c "from backend.ingestion.index import rebuild_index; rebuild_index(reset=True)"
```

Cette commande :

1. charge les documents de `data/pdfs` ;
2. les découpe en chunks ;
3. calcule leurs embeddings ;
4. crée ou remplace le dossier `chroma_db`.

## Démarrer l'application

### 1. Démarrer l'API FastAPI

Dans un premier terminal :

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.api.main:app --reload --port 8000
```

API :

```text
http://127.0.0.1:8000
```

Documentation interactive :

```text
http://127.0.0.1:8000/docs
```

### 2. Démarrer Streamlit

Dans un deuxième terminal :

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend_streamlit.py
```

Interface :

```text
http://localhost:8501
```

## API

### Vérifier l'état de l'API

```http
GET /health
```

Réponse :

```json
{
  "status": "ok"
}
```

### Poser une question

```http
POST /chat
Content-Type: application/json
```

Requête :

```json
{
  "message": "Explique le roll-up en OLAP",
  "session_id": null
}
```

Réponse :

```json
{
  "session_id": "a8c3e5d2-0000-0000-0000-000000000000",
  "answer": "Le roll-up permet de ...",
  "sources": [
    {
      "source": "cours.pdf",
      "page": 4,
      "chunk_id": "a83b2c17f8d20c45",
      "snippet": "Le roll-up permet de ..."
    }
  ],
  "latency_ms": 1250
}
```

Autres routes utiles :

```text
GET  /index/status
GET  /debug/retrieve?q=roll-up&k=5
POST /debug/retrieve
GET  /sources/{chunk_id}
```

## Configuration

La configuration locale se trouve dans `.env`. Le fichier `.env` ne doit pas
être commité. Utiliser `.env.example` comme modèle.

| Variable | Description | Exemple |
|---|---|---|
| `CHAT_MODEL` | Modèle utilisé pour générer les réponses | `llama3.1` |
| `EMBEDDING_MODEL` | Modèle utilisé pour les embeddings | `nomic-embed-text` |
| `DATA_DIR` | Dossier des documents | `data/pdfs` |
| `CHROMA_DIR` | Dossier de l'index vectoriel | `chroma_db` |
| `RETRIEVAL_K` | Nombre de candidats récupérés | `12` |
| `FINAL_K` | Nombre de chunks transmis au modèle | `4` |
| `CHUNK_SIZE` | Taille des chunks | `800` |
| `CHUNK_OVERLAP` | Chevauchement entre chunks | `150` |

## Mémoire conversationnelle

Chaque conversation possède un `session_id`. Les messages et les résumés sont
stockés localement dans `conversations.db`.

Cette base est ignorée par Git, car elle peut contenir des questions et des
réponses privées.

## Reranking

Le système peut récupérer plusieurs chunks, puis demander à un LLM de choisir
les plus pertinents. Cette fonctionnalité est contrôlée par :

```python
RERANK_ENABLED = False
```

Le reranking peut améliorer la pertinence, mais augmente la latence et le
nombre d'appels au modèle.

## Données exclues de Git

Les éléments suivants sont volontairement ignorés :

```text
.env
.venv/
__pycache__/
*.pyc
chroma_db/
*.db
*.sqlite3
data/pdfs/*
```

Ils peuvent contenir des secrets, des données privées, des fichiers générés ou
des dépendances propres à une machine.

## Dépannage

### `Index introuvable`

Construire l'index :

```powershell
python -c "from backend.ingestion.index import rebuild_index; rebuild_index(reset=True)"
```

### Modèle Ollama introuvable

Vérifier les modèles installés :

```powershell
ollama list
```

Puis installer les modèles nécessaires :

```powershell
ollama pull llama3.1
ollama pull nomic-embed-text
```

### L'interface ne peut pas contacter l'API

Vérifier que FastAPI est démarré sur le port `8000` :

```powershell
Invoke-WebRequest http://127.0.0.1:8000/health
```

## Améliorations possibles

- charger réellement toutes les variables `.env` dans `config.py` ;
- conserver une seule implémentation de la mémoire SQLite ;
- ajouter des tests unitaires et des tests d'évaluation RAG ;
- ajouter une authentification à l'API ;
- remplacer SQLite par PostgreSQL en production ;
- ajouter un système de logs structuré ;
- ajouter une validation automatique des citations ;
- conteneuriser l'API et l'interface ;
- ajouter une pipeline CI pour les tests et le linting.

## Licence

Ajouter ici la licence choisie pour le projet, par exemple MIT, avant de
publier une version destinée à être réutilisée par d'autres personnes.