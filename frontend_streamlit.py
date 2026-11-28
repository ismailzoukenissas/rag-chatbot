import itertools
import json

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")
st.title("🤖 RAG Chatbot (API + Ollama)")
st.caption("Pose une question, il répond avec tes PDFs + sources.")

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚙️ Recherche")
    mode = st.radio(
        "Représentation utilisée",
        options=["vector", "graph", "hybrid"],
        format_func={"vector": "🧮 Vecteurs (ChromaDB)", "graph": "🕸️ Graphe (NetworkX)", "hybrid": "🔀 Hybride"}.get,
        help="Le mode graphe nécessite une ingestion avec --graph.",
    )


def show_details(meta: dict) -> None:
    if meta.get("facts"):
        with st.expander("🕸️ Faits du graphe"):
            st.caption("Entités : " + ", ".join(meta.get("entities", [])))
            for f in meta["facts"]:
                st.markdown(f"- {f}")

    with st.expander("📚 Sources"):
        for s in meta.get("sources", []):
            page = f" (page {s['page']})" if s.get("page") is not None else ""
            st.markdown(f"- **{s['source']}**{page} — chunk `{s['chunk_id']}`")
            st.write(s["snippet"][:400] + "…")


# Afficher l'historique
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Écris ta question...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    payload = {"message": prompt, "session_id": st.session_state.session_id, "mode": mode}
    meta: dict = {}
    result: dict = {}

    def tokens():
        """Lit le flux NDJSON de l'API et renvoie le texte au fur et à mesure."""
        with requests.post(f"{API_URL}/chat/stream", json=payload, stream=True, timeout=600) as r:
            if not r.ok:
                result["error"] = r.json().get("detail", r.text)
                return
            for line in r.iter_lines(decode_unicode=True):
                if not line:
                    continue
                event = json.loads(line)
                if event["type"] == "meta":
                    meta.update(event)
                elif event["type"] == "token":
                    yield event["text"]
                elif event["type"] == "done":
                    result["latency_ms"] = event["latency_ms"]
                elif event["type"] == "error":
                    result["error"] = event["detail"]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche dans les documents..."):
                stream = tokens()
                first = next(stream, "")  # attend le 1er mot : recherche + début de la génération
            answer = st.write_stream(itertools.chain([first], stream)) if first else ""
        except requests.ConnectionError:
            st.error("Impossible de contacter l'API. Est-elle lancée sur le port 8000 ?")
            st.stop()

        if result.get("error"):
            st.error(result["error"])
            st.stop()

        st.session_state.session_id = meta.get("session_id", st.session_state.session_id)
        if "latency_ms" in result:
            st.caption(f"⏱️ {result['latency_ms']} ms · mode {meta.get('mode')}")
        show_details(meta)

    st.session_state.messages.append({"role": "assistant", "content": answer})
