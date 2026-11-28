"""Tous les prompts envoyés au LLM."""
from langchain_core.prompts import PromptTemplate


ANSWER_PROMPT = PromptTemplate.from_template(
"""
Tu es un assistant RAG.
Tu dois répondre UNIQUEMENT avec les informations présentes dans le CONTEXTE.
Si la réponse n'est pas dans le contexte, dis clairement : "Je ne trouve pas cette information dans tes documents."

Règles :
- Répond en français
- Structure en points (titres courts + bullets)
- Pas d'invention

CONTEXTE:
{context}

QUESTION:
{question}

RÉPONSE:
"""
)


RERANK_PROMPT = PromptTemplate.from_template(
"""
Tu es un reranker. Tu dois choisir les {top_n} meilleurs extraits qui aident à répondre à la QUESTION.
Retourne uniquement une liste d'indices, séparés par des virgules. Exemple: 2,5,7,9

QUESTION: {query}

EXTRAITS:
{candidates}

INDICES:
""".strip()
)


SUMMARY_PROMPT = PromptTemplate.from_template(
"""
Tu es un assistant qui maintient un résumé court d'une conversation.
But: garder seulement les infos importantes (objectifs, contraintes, décisions).
Résumé actuel:
{old}

Nouveaux messages:
User: {user_msg}
Assistant: {assistant_msg}

Écris un nouveau résumé court (max 8 lignes):
""".strip()
)


GRAPH_EXTRACTION_PROMPT = PromptTemplate.from_template(
"""
Extrais un graphe de connaissances à partir du TEXTE.
- entities : les concepts, personnes, organisations, méthodes ou termes techniques importants.
- relations : des liens courts entre deux entités de la liste (verbe ou groupe verbal, en français).
Utilise les noms tels qu'ils apparaissent dans le texte. Maximum 10 entités et 10 relations.

Réponds UNIQUEMENT en JSON avec ce format :
{{"entities": [{{"name": "...", "type": "..."}}],
  "relations": [{{"source": "...", "relation": "...", "target": "..."}}]}}

TEXTE:
{text}
""".strip()
)


QUERY_ENTITIES_PROMPT = PromptTemplate.from_template(
"""
Liste les entités (concepts, termes techniques, noms propres) mentionnées dans la QUESTION.
Réponds UNIQUEMENT en JSON : {{"entities": ["...", "..."]}}

QUESTION: {question}
""".strip()
)
