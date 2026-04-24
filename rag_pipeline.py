"""
rag_pipeline.py
---------------
Coeur du système RAG pour les 3 PDFs sur la circoncision pédiatrique.

Pipeline :
  PDF files → PyPDF loader → Text splitter → Embeddings → FAISS VectorDB
             → Retriever → LLM (Ollama llama3.2) → Réponse sourcée
"""

import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ─────────────────────────────────────────
# 1. Configuration
# ─────────────────────────────────────────
load_dotenv()

DATA_DIR  = Path(__file__).parent / "data"
INDEX_DIR = Path(__file__).parent / "faiss_index"

PDF_FILES = [
    "Circumnision_pediatric.pdf",
    "Complication_following_self-circumcision.pdf",
    "Late_complications.pdf",
]

# ─────────────────────────────────────────
# 2. Chargement et découpage des PDFs
# ─────────────────────────────────────────
def load_documents():
    """Charge tous les PDFs et retourne une liste de documents LangChain."""
    all_docs = []
    for pdf_name in PDF_FILES:
        pdf_path = DATA_DIR / pdf_name
        if not pdf_path.exists():
            print(f"[WARN] Fichier introuvable : {pdf_path}")
            continue

        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = pdf_name

        all_docs.extend(docs)
        print(f"[OK] Chargé : {pdf_name} ({len(docs)} pages)")

    print(f"\n[INFO] Total : {len(all_docs)} pages chargées\n")
    return all_docs


def split_documents(documents):
    """Découpe les documents en chunks pour le vectorstore."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " "],
    )
    chunks = splitter.split_documents(documents)
    print(f"[INFO] {len(chunks)} chunks créés après découpage\n")
    return chunks


# ─────────────────────────────────────────
# 3. Embeddings (HuggingFace — gratuit, local)
# ─────────────────────────────────────────
def get_embeddings():
    """
    Retourne le modèle d'embeddings HuggingFace.
    all-MiniLM-L6-v2 : rapide, léger, très bon pour la recherche sémantique.
    Téléchargé automatiquement au premier lancement (~90 MB).
    """
    print("[INFO] Chargement des embeddings (HuggingFace all-MiniLM-L6-v2)...")
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ─────────────────────────────────────────
# 4. Création / Chargement du VectorStore FAISS
# ─────────────────────────────────────────
def build_vectorstore(chunks):
    """Crée les embeddings et les stocke dans FAISS."""
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    INDEX_DIR.mkdir(exist_ok=True)
    vectorstore.save_local(str(INDEX_DIR))
    print(f"[OK] Index FAISS sauvegardé dans : {INDEX_DIR}\n")
    return vectorstore


def load_vectorstore():
    """Charge un index FAISS déjà existant."""
    embeddings = get_embeddings()
    vectorstore = FAISS.load_local(
        str(INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    print("[OK] Index FAISS chargé depuis le disque\n")
    return vectorstore


def get_vectorstore(force_rebuild=False):
    """Retourne le vectorstore (reconstruit si nécessaire)."""
    if not force_rebuild and (INDEX_DIR / "index.faiss").exists():
        return load_vectorstore()

    documents = load_documents()
    chunks    = split_documents(documents)
    return build_vectorstore(chunks)


# ─────────────────────────────────────────
# 5. Prompt personnalisé médical
# ─────────────────────────────────────────
MEDICAL_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
Tu es un assistant médical expert en urologie pédiatrique.
Tu réponds uniquement en te basant sur les documents fournis.
Si la réponse n'est pas dans les documents, dis-le clairement.
Cite toujours la source (nom du fichier et numéro de page).
Réponds en français, de façon claire et structurée.

━━━━━━━━━━━━━━━━━━
CONTEXTE EXTRAIT DES DOCUMENTS :
{context}
━━━━━━━━━━━━━━━━━━

QUESTION : {question}

RÉPONSE :""",
)


# ─────────────────────────────────────────
# 6. Chaîne RAG complète
# ─────────────────────────────────────────
def build_rag_chain(vectorstore, k=4):
    """
    Construit la chaîne RAG avec :
    - Retriever FAISS (top-k chunks)
    - LLM Ollama llama3.2 (local, gratuit)
    - Prompt médical personnalisé
    """
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

    print("[INFO] Connexion à Ollama (llama3.2)...")
    llm = ChatOllama(
        model="llama3.2",
        temperature=0,      # déterministe pour les réponses médicales
        num_predict=1000,   # équivalent de max_tokens
    )

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": MEDICAL_PROMPT},
    )
    return chain


# ─────────────────────────────────────────
# 7. Fonction principale de query
# ─────────────────────────────────────────
def ask(chain, question: str) -> dict:
    """
    Pose une question au système RAG.
    Retourne la réponse + les sources utilisées.
    """
    result = chain.invoke({"query": question})

    answer = result["result"]
    sources = []
    seen = set()

    for doc in result["source_documents"]:
        key = (doc.metadata.get("source_file"), doc.metadata.get("page"))
        if key not in seen:
            seen.add(key)
            sources.append({
                "file": doc.metadata.get("source_file", "unknown"),
                "page": doc.metadata.get("page", "?"),
                "excerpt": doc.page_content[:200] + "...",
            })

    return {"answer": answer, "sources": sources}


# ─────────────────────────────────────────
# 8. Affichage formaté
# ─────────────────────────────────────────
def display_result(result: dict):
    print("\n" + "═" * 60)
    print("📋 RÉPONSE :")
    print("─" * 60)
    print(result["answer"])
    print("\n📚 SOURCES UTILISÉES :")
    print("─" * 60)
    for i, src in enumerate(result["sources"], 1):
        print(f"  [{i}] {src['file']} — Page {src['page']}")
        print(f"      Extrait : {src['excerpt'][:120]}...")
    print("═" * 60 + "\n")