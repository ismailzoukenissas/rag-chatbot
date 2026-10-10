import streamlit as st
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate


DB_DIR = "chroma_db"

PROMPT = PromptTemplate.from_template(
"""
Tu es un assistant qui répond UNIQUEMENT à partir des extraits fournis (CONTEXTE).
Si l'information n'est pas dans le contexte, dis clairement: "Je ne trouve pas ça dans tes documents."

CONTEXTE:
{context}

QUESTION:
{question}

RÉPONSE (en français, claire, structurée, avec points clés):
"""
)

st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("📚 Chatbot RAG (PDFs)")

embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

llm = Ollama(model="llama3.1", temperature=0.2)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Afficher l'historique
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Pose ta question sur tes PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Retrieval
    docs = vectordb.similarity_search(question, k=4)

    context = "\n\n".join(
        [f"[Source: {d.metadata.get('source','?')}, page {d.metadata.get('page','?')}] \n{d.page_content}"
         for d in docs]
    )

    prompt = PROMPT.format(context=context, question=question)
    answer = llm.invoke(prompt)

    with st.chat_message("assistant"):
        st.markdown(answer)

        st.markdown("### 🔎 Sources utilisées")
        for i, d in enumerate(docs, 1):
            src = d.metadata.get("source", "?")
            page = d.metadata.get("page", "?")
            st.markdown(f"**{i}. {src} — page {page}**")
            st.caption(d.page_content[:350] + ("..." if len(d.page_content) > 350 else ""))

    st.session_state.messages.append({"role": "assistant", "content": answer})
