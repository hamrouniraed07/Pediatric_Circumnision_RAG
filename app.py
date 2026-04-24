"""
app.py
------
Interface web Streamlit pour le RAG Circoncision Pédiatrique.

Usage : streamlit run app.py
"""

import streamlit as st
from rag_pipeline import get_vectorstore, build_rag_chain, ask

# ─────────────────────────────────────────
# Configuration Streamlit
# ─────────────────────────────────────────
st.set_page_config(
    page_title="RAG — Circoncision Pédiatrique",
    page_icon="🏥",
    layout="wide",
)

st.title("🏥 RAG — Circoncision Pédiatrique")
st.markdown("""
Système de questions-réponses basé sur **3 articles médicaux scientifiques** :
- 📄 *Conventional vs. device-assisted paediatric circumcision* (méta-analyse, 2025)
- 📄 *Foreskin necrosis – Complication following self-circumcision* (case report, 2021)
- 📄 *Late complications of circumcision* (Al-Rawi, 2011)
""")
st.divider()

# ─────────────────────────────────────────
# Chargement du pipeline (mis en cache)
# ─────────────────────────────────────────
@st.cache_resource
def load_chain():
    vs    = get_vectorstore()
    chain = build_rag_chain(vs)
    return chain

with st.spinner("⏳ Chargement du système RAG..."):
    chain = load_chain()
st.success("✅ Système prêt !")

# ─────────────────────────────────────────
# Sidebar — questions suggérées
# ─────────────────────────────────────────
st.sidebar.header("💡 Questions suggérées")
SUGGESTED = [
    "Quelles sont les complications les plus fréquentes ?",
    "Quelle est la différence entre Plastibell et technique conventionnelle ?",
    "Quels risques pose l'auto-circoncision ?",
    "Qu'est-ce que la sténose méatale ?",
    "Quel est le temps opératoire moyen selon la technique ?",
    "Quelles complications tardives peut-on observer ?",
    "Quel est le taux d'infection selon les études ?",
]

for q in SUGGESTED:
    if st.sidebar.button(q, use_container_width=True):
        st.session_state["question"] = q

st.sidebar.divider()
st.sidebar.markdown("**📊 Infos sur les données**")
st.sidebar.markdown("- 3 PDFs médicaux\n- ~23 pages\n- Embeddings : HuggingFace (all-MiniLM-L6-v2)\n- LLM : Ollama (llama3.2)\n- VectorDB : FAISS")

# ─────────────────────────────────────────
# Zone de question principale
# ─────────────────────────────────────────
default_q = st.session_state.get("question", "")
question  = st.text_input(
    "❓ Posez votre question médicale :",
    value=default_q,
    placeholder="Ex: Quelles sont les complications post-circoncision chez le nourrisson ?",
)

col1, col2 = st.columns([1, 5])
with col1:
    submit = st.button("🔍 Rechercher", type="primary", use_container_width=True)
with col2:
    clear = st.button("🗑️ Effacer", use_container_width=False)

if clear:
    st.session_state["question"] = ""
    st.rerun()

# ─────────────────────────────────────────
# Réponse RAG
# ─────────────────────────────────────────
if submit and question.strip():
    with st.spinner("🔎 Recherche dans les documents..."):
        result = ask(chain, question)

    st.subheader("📋 Réponse")
    st.markdown(result["answer"])

    st.subheader("📚 Sources utilisées")
    for i, src in enumerate(result["sources"], 1):
        with st.expander(f"[{i}] {src['file']} — Page {src['page']}"):
            st.markdown(f"**Extrait :**\n\n{src['excerpt']}")

elif submit and not question.strip():
    st.warning("⚠️ Veuillez entrer une question.")

# ─────────────────────────────────────────
# Historique de session
# ─────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []

if submit and question.strip() and "result" in dir():
    st.session_state["history"].append({
        "q": question,
        "a": result["answer"][:300] + "...",
    })

if st.session_state.get("history"):
    st.divider()
    st.subheader("🕓 Historique de la session")
    for i, item in enumerate(reversed(st.session_state["history"][-5:]), 1):
        with st.expander(f"Q{i}: {item['q'][:70]}..."):
            st.markdown(item["a"])

