import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 RAG Chatbot (API + Ollama)")
st.caption("Pose une question, il répond avec tes PDFs + sources.")

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# Afficher l'historique
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Écris ta question...")

if prompt:
    # afficher le message user
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # appeler l'API
    payload = {"message": prompt, "session_id": st.session_state.session_id}

    with st.chat_message("assistant"):
        with st.spinner("Réflexion..."):
            r = requests.post(f"{API_URL}/chat", json=payload, timeout=300)
            r.raise_for_status()
            data = r.json()

        st.session_state.session_id = data["session_id"]
        answer = data["answer"]
        sources = data["sources"]
        latency = data["latency_ms"]

        st.markdown(answer)
        st.caption(f"⏱️ {latency} ms")

        # afficher sources
        with st.expander("📚 Sources"):
            for s in sources:
                st.markdown(f"- **{s['source']}** (page {s['page']}) — chunk `{s['chunk_id']}`")
                st.write(s["snippet"][:400] + "…")

    st.session_state.messages.append({"role": "assistant", "content": answer})
