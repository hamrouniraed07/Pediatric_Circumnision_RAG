# 🏥 RAG — Pediatric Circumcision

A Retrieval-Augmented Generation (RAG) system for querying **3 peer-reviewed medical articles** on pediatric circumcision.  
The pipeline runs entirely on local models — **HuggingFace embeddings** and an **Ollama LLM** — making it **completely free and offline** after the initial model downloads.

---

## 📁 Project Structure

```
.
├── data/                                           # Source medical PDFs
│   ├── Circumnision pediatric.pdf                  # RCT meta-analysis (2025)
│   ├── Complication following self-circumcision.pdf # Case report (2021)
│   └── Late_complications.pdf                      # Late complications review (2011)
│
├── faiss_index/                                    # FAISS vector index (auto-generated)
│
├── rag_pipeline.py     # ⚙️  Core RAG engine (load, embed, chain)
├── main.py             # 💻  Command-line interface (CLI)
├── app.py              # 🌐  Interactive web UI (Streamlit)
├── evaluate.py         # 📊  Retriever & answer evaluation
├── requirements.txt    # 📦  Python dependencies
├── .gitignore          # 🚫  Git ignored files
└── README.md           # 📖  This file
```

---

## 🧠 RAG Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│  📄 PDFs  →  PyPDF Loader  →  RecursiveCharacterTextSplitter           │
│                                   (chunk_size=800, overlap=150)         │
│                                          │                              │
│                                          ▼                              │
│                     HuggingFace Embeddings (all-MiniLM-L6-v2)           │
│                                          │                              │
│                                          ▼                              │
│                                FAISS VectorStore (CPU)                  │
│                                          │                              │
│              Question  ─────────────────►│                              │
│                                          ▼                              │
│                               Retriever (top-k=4 chunks)                │
│                                          │                              │
│                                          ▼                              │
│                      Custom Medical Prompt + Ollama LLM                 │
│                                          │    (llama3.2, temperature=0) │
│                                          ▼                              │
│                       Sourced Answer + References 📚                    │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Installation

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and the `llama3.2` model pulled:
  ```bash
  ollama pull llama3.2
  ```

### 1. Clone & install dependencies

```bash
cd RAG
pip install -r requirements.txt
```

Main dependencies:

| Package | Version | Purpose |
|---------|---------|---------|
| `langchain` | 0.3.0 | RAG pipeline orchestration |
| `langchain-community` | 0.3.0 | Community integrations |
| `langchain-openai` | 0.2.0 | *(future compatibility)* |
| `faiss-cpu` | 1.8.0 | Local vector database |
| `pypdf` | 4.3.1 | PDF text extraction |
| `sentence-transformers` | 3.0.1 | HuggingFace embedding model |
| `openai` | 1.51.0 | *(future compatibility)* |
| `tiktoken` | 0.7.0 | Tokenization |
| `python-dotenv` | 1.0.1 | Environment variables |

> **Note:** The system runs **100 % locally** — no OpenAI API key is required. The `openai` and `langchain-openai` packages are listed for future compatibility only.

---

## 🖥️ Usage

### CLI — `main.py`

```bash
# Interactive chat mode (default)
python main.py

# Rebuild the FAISS index from PDFs
python main.py --rebuild

# Run demo questions
python main.py --demo

# Single question mode
python main.py --question "What are the complications of the Plastibell technique?"
```

### Web UI — `app.py` (Streamlit)

```bash
streamlit run app.py
# → Opens automatically at http://localhost:8501
```

Web interface features:
- Free-text medical question input
- Suggested questions in the sidebar
- Sourced answers with cited references
- Session history

### Evaluation — `evaluate.py`

```bash
python evaluate.py
```

Evaluates two metrics on a 4-question test set:
1. **Retriever precision** — is the correct document retrieved?
2. **Answer accuracy** — are the expected keywords present in the answer?

---

## ⚙️ Configuration

Key parameters in `rag_pipeline.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 800 | Text chunk size (characters) |
| `chunk_overlap` | 150 | Overlap between consecutive chunks |
| `k` (retriever) | 4 | Number of chunks retrieved per query |
| `embeddings` | `all-MiniLM-L6-v2` | HuggingFace model (~90 MB, auto-downloaded) |
| `llm` | `llama3.2` | Local Ollama model |
| `temperature` | 0 | Deterministic responses (critical for medical context) |

---

## 📚 Source Documents

| File | Type | Content | Patients |
|------|------|---------|----------|
| `Circumnision pediatric.pdf` | RCT meta-analysis (2025) | Conventional vs. device-assisted pediatric circumcision | 23,490 |
| `Complication following self-circumcision.pdf` | Case report (2021) | Foreskin necrosis after self-circumcision | 1 |
| `Late_complications.pdf` | Retrospective review (2011) | Late complications: phimosis, meatal stenosis, buried penis... | 45 |

---

## 💡 Sample Questions

- *What are the most frequent complications after pediatric circumcision?*
- *What is the difference between the conventional technique and the device-assisted technique?*
- *What are the risks of self-circumcision?*
- *What is meatal stenosis and how is it treated?*
- *What are the advantages of the Plastibell technique over conventional surgery?*
- *What is the average operative time for each technique?*

---

## 🛠️ Tech Stack

- **LangChain** — RAG pipeline orchestration and chains
- **HuggingFace (sentence-transformers)** — Local semantic embeddings (`all-MiniLM-L6-v2`)
- **Ollama** — Local LLM (`llama3.2`) for answer generation
- **FAISS (CPU)** — Fast, lightweight vector search
- **PyPDF** — Raw text extraction from PDF articles
- **Streamlit** — Interactive web interface
- **python-dotenv** — Environment variable management

---

## 📝 License & Disclaimer

This project is for **educational and research purposes only**. Generated answers are based solely on the provided documents and do **not** constitute professional medical advice.

---

*Project by **Raed Mohamed Amin Hamrouni** — Data Science & AI Engineering Student*

