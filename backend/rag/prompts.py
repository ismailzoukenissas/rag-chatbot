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
