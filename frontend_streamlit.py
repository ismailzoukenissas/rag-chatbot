import itertools
import json

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RAG Chatbot", page_icon="", layout="wide")
st.title(" RAG Chatbot ")
st.caption("Pose une question, il répond avec tes PDFs + sources.")

if "session_id" not in st.session_state:
    st.session_state.session_id = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "staff_key" not in st.session_state:
    st.session_state.staff_key = None  # None = guest


def auth_headers() -> dict:
    """Sans clé : guest. Avec la clé staff : le serveur nous reconnaît comme staff."""
    key = st.session_state.staff_key
    return {"Authorization": f"Bearer {key}"} if key else {}


with st.sidebar:
    st.header(" Accès")
    if st.session_state.staff_key:
        st.success("Connecté en tant que **staff**")
        if st.button("Se déconnecter"):
            st.session_state.staff_key = None
            st.rerun()
    else:
        st.info("Connecté en tant que **guest**")
        key = st.text_input("Clé staff (optionnel)", type="password")
        if st.button("Se connecter") and key:
            try:
                r = requests.get(f"{API_URL}/whoami", headers={"Authorization": f"Bearer {key}"}, timeout=10)
            except requests.ConnectionError:
                st.error("Impossible de contacter l'API.")
            else:
                if r.ok and r.json().get("role") == "staff":
                    st.session_state.staff_key = key
                    st.rerun()
                else:
                    st.error("Clé invalide.")


    st.header("⚙️ Recherche")
    mode = st.radio(
        "Représentation utilisée",
        options=["auto", "hybrid", "vector", "graph"],
        format_func={"auto": "🧭 Auto (routeur)", "hybrid": "Hybride (vecteurs + BM25 + graphe, RRF)",
                     "vector": "Vecteurs (ChromaDB)", "graph": "Graphe (NetworkX)"}.get,
        help="Auto : le routeur choisit la source selon la question, avec repli. "
             "Le mode graphe nécessite une ingestion avec --graph.",
    )


def show_details(meta: dict) -> None:
    route = meta.get("route") or {}
    if route:
        fallback = " (repli)" if route.get("fallback_used") else ""
        st.caption(f"🧭 Routeur : règle « {route.get('rule')} » → {route.get('used')}{fallback}")
    if meta.get("abstained"):
        st.caption(f"🛑 Abstention : meilleur score {meta.get('best_score')} "
                   f"{'<' if meta.get('best_score', 0) < meta.get('floor', 0) else '≥'} seuil {meta.get('floor')}")
        return
    if meta.get("facts"):
        with st.expander("🕸️ Faits du graphe"):
            st.caption("Entités : " + ", ".join(meta.get("entities", [])))
            for f in meta["facts"]:
                st.markdown(f"- {f}")

    with st.expander(" Sources"):
        for s in meta.get("sources", []):
            page = f" p.{s['page']}" if s.get("page") is not None else (f" {s['timestamp']}" if s.get("timestamp") else "")
            st.markdown(f"- **{s['source']}{page}** — chunk `{s['chunk_id']}`")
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
        with requests.post(f"{API_URL}/chat/stream", json=payload, headers=auth_headers(), stream=True, timeout=600) as r:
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
                    meta["abstained"] = event.get("abstained", meta.get("abstained"))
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
            st.caption(f"⏱️ {result['latency_ms']} ms · mode {meta.get('mode')} · rôle {meta.get('role', 'guest')}")
        show_details(meta)

    st.session_state.messages.append({"role": "assistant", "content": answer})
