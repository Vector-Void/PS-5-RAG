# Multi-Mode RAG System — Fast, Heavy & Auto

An academic, practical, and beginner-friendly Retrieval-Augmented Generation (RAG) system built with **FastAPI**, **LangChain**, persistent **ChromaDB**, **rank-bm25**, **SentenceTransformers Cross-Encoder**, and **Groq LLM** inference.

Designed for second-year engineering students and AI researchers to understand how retrieval strategies genuinely impact RAG answer precision and overhead.

---

## 📌 1. Project Overview

Retrieval-Augmented Generation (RAG) is a technique where an AI model retrieves factual passages from external documents before generating an answer. Most basic RAG implementations use only one generic retrieval method (usually dense vector search). 

However, real-world document QA presents distinct challenges:
- Simple definition questions only need fast, low-overhead semantic matching.
- Multi-concept questions, detailed comparisons, and exact textbook activity references require deeper, hybrid keyword + semantic retrieval and re-ranking.

This project implements **three selectable RAG retrieval modes**:
1. **FAST (Default)**: Pure dense semantic vector retrieval via ChromaDB.
2. **HEAVY**: Hybrid retrieval (Dense ChromaDB + Sparse BM25), Reciprocal Rank Fusion (RRF), and Cross-Encoder re-ranking.
3. **AUTO**: Deterministic Python-based query complexity analyzer that scores queries across 5 dimensions, picks Fast or Heavy, and transparently escalates if initial retrieval context is inadequate.

---

## ⚡ 2. The Three Retrieval Modes Explained

### Mode 1: FAST (Semantic Vector Retrieval)
- **Concept**: Converts the user's question into a 384-dimensional dense vector using `all-MiniLM-L6-v2` and searches ChromaDB using cosine similarity.
- **When to use**: Factual questions, broad definitions, and conceptual questions (e.g., *"Define photosynthesis"*).
- **Execution Pipeline**:
  ```text
  User Question ──► Query Embedding ──► ChromaDB Similarity Search ──► Top-K Chunks ──► Groq LLM ──► Grounded Answer
  ```
- **Benefits**: Ultra-low latency, minimal CPU overhead, no secondary re-ranking.

---

### Mode 2: HEAVY (Hybrid Retrieval + RRF + Cross-Encoder Reranking)
- **Concept**: Combines semantic embeddings with exact keyword matching to handle specialized terminology, activity numbers, and complex multi-passage questions.
- **When to use**: Comparisons, exact experiment observations, textbook activity references, and questions requiring multiple supporting passages (e.g., *"Explain Joseph Priestley's experiment, including observations and conclusion"*).
- **Execution Pipeline**:
  ```text
                      ┌──► Dense Retrieval (ChromaDB) ──────┐
  User Question ──────┤                                     ├──► Reciprocal Rank Fusion (RRF k=60) ──► Cross-Encoder Reranking ──► Groq LLM ──► Answer
                      └──► Sparse Keyword Retrieval (BM25) ─┘
  ```
- **Core Components**:
  1. **BM25 Sparse Retrieval (`rank-bm25`)**: Matches exact keywords, numbers (e.g. `Activity 6.2`), and scientist names.
  2. **Reciprocal Rank Fusion (RRF)**: Merges dense and sparse rankings using:
     $$RRF(d) = \sum_{m \in \{Dense, BM25\}} \frac{1}{60 + \text{rank}_m(d)}$$
     *(Avoids score scale mismatches between cosine similarity and BM25 scores).*
  3. **Cross-Encoder Reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`)**: Evaluates full cross-attention over `(query, passage)` pairs and selects the highest scoring 3–5 chunks.

---

### Mode 3: AUTO (Algorithmic Routing & Escalation)
- **Concept**: Evaluates query complexity without making an expensive extra LLM call. It computes a 5-factor complexity score $C$:
  $$C = 0.20 N + 0.20 R + 0.25 L + 0.15 D + 0.20 E$$
  - $N$ = Number of concepts (matched keyphrases and scientific terms).
  - $R$ = Relationships between concepts (*compare, differentiate, versus, causes*).
  - $L$ = Reasoning requirements (*derive, prove, calculate, explain step by step*).
  - $D$ = Requested depth (*in detail, thoroughly, comprehensive*).
  - $E$ = Exact information (*Activity \d+\.\d+, Chapter \d+, dates, named scientists*).
- **Routing Decision**:
  - If $C \ge 0.55 \implies$ Routes directly to **HEAVY**.
  - If $C < 0.55 \implies$ Routes to **FAST**.
- **Transparent Retrieval Escalation**:
  If Fast mode is selected, the router assesses initial chunk relevance and checks if required exact entities (e.g. `Activity 6.2`) were found. If context is insufficient, it **escalates to Heavy mode** once, displaying:
  > *"Escalated to Heavy — initial retrieval lacked required exact reference 'Activity 6.2'."*

---

## 🛠️ 3. Technology Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend API** | FastAPI, Uvicorn | High-performance asynchronous REST API |
| **Vector Database** | ChromaDB (Persistent) | Serverless dense vector storage and cosine similarity search |
| **Sparse Retrieval** | `rank-bm25` | BM25Okapi keyword search over document chunks |
| **Dense Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | 384-dimensional semantic passage and query embeddings |
| **Passage Reranking**| `cross-encoder/ms-marco-MiniLM-L-6-v2` | SentenceTransformers cross-attention passage scoring |
| **Terminology NLP** | KeyBERT & Regex Patterns | Automated keyphrase and activity extraction during ingestion |
| **Answer Generation**| Groq API (`llama-3.3-70b-versatile`) via LangChain | Fast, grounded, hallucination-free generation with citations |
| **Frontend UI** | HTML5, Vanilla JavaScript, Clean CSS | Minimal, academic document reader interface |

---

## 📂 4. Project File Structure

```text
techX ps5/
├── .env.example               # Sample environment configuration
├── requirements.txt           # Verified project dependencies
├── README.md                  # Comprehensive technical documentation
├── app.py                     # FastAPI application & REST endpoints
├── test_suite.py              # Automated test suite for Fast, Heavy & Auto modes
├── test_api_and_edge_cases.py # Automated test suite for API endpoints and edge cases
├── data/
│   ├── uploads/               # PDF and TXT documents
│   │   └── class10_science_sample.txt # Class 10 Science benchmark text
│   └── chroma_db/             # Persistent ChromaDB storage
├── src/
│   ├── __init__.py            # Clean module exports
│   ├── document_loader.py     # Robust PDF & TXT extraction with OCR fallback
│   ├── text_splitter.py       # Recursive chunking with deterministic chunk IDs
│   ├── embeddings.py          # HuggingFace all-MiniLM-L6-v2 loader
│   ├── vector_store.py        # ChromaDB manager (incremental add & delete)
│   ├── bm25_retriever.py      # rank-bm25 sparse retriever & tokenizer
│   ├── reranker.py            # SentenceTransformers CrossEncoder reranker
│   ├── terminology_extractor.py # KeyBERT & entity extractor
│   ├── query_analyzer.py      # 5-factor complexity scoring engine
│   ├── query_router.py        # Multi-mode coordinator with escalation
│   ├── document_manager.py    # Synchronizes disk, ChromaDB, and BM25 indices
│   └── rag_pipeline.py        # LangChain Groq grounded generation chain
└── static/
    ├── index.html             # Minimal academic web interface
    ├── style.css              # Non-AI clean CSS stylesheet
    └── app.js                 # Frontend interactions & API bindings
```

---

## 🚀 5. Installation & Setup (Windows PowerShell)

### Step 1: Open PowerShell and Navigate to the Repository

```powershell
cd "c:\Users\Bosshrut\vs_code\antigravity\PS 5 RAG\techX ps5"
```

### Step 2: Create and Activate Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Required Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

Create `.env` from the provided `.env.example`:

```powershell
Copy-Item .env.example .env
```

Open `.env` and enter your Groq API key (free at [https://console.groq.com/keys](https://console.groq.com/keys)):

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
PORT=8000
```

*(Note: Even without a Groq API key, the system runs locally and performs complete retrieval, ranking, and Auto routing, displaying the retrieved source passages).*

---

## 💻 6. Running the Application

### Launch the Server

Run the application with Python:

```powershell
python app.py
```

or using `uvicorn`:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

Then open your browser at:
👉 **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

## 🧪 7. Verification & Testing

### Option A: Run the Retrieval & Auto Routing Test Suite

Verifies FAST mode, HEAVY mode, and all three AUTO mode test cases using Class 10 Science benchmark questions:

```powershell
python test_suite.py
```

Expected output:
```text
======================================================================
🧪 MULTI-MODE RAG SYSTEM COMPREHENSIVE TEST SUITE
======================================================================
  ✓ FAST mode retrieval PASSED
  ✓ HEAVY mode hybrid retrieval & Cross-Encoder reranking PASSED
  ✓ AUTO Test 1 PASSED (selected Fast — score 0.05)
  ✓ AUTO Test 2 PASSED (selected Heavy — score 0.65)
  ✓ AUTO Test 3 PASSED (escalated to Heavy — required reference detected)
  ✓ Document deletion cleanly removed ChromaDB chunks and synced BM25
======================================================================
🎉 ALL RETRIEVAL & AUTO ROUTING TESTS PASSED PERFECTLY!
======================================================================
```

### Option B: Run the API & Edge Cases Test Suite

Verifies API endpoints (`/api/status`, `/api/upload`, `/api/index`, `/api/query`, `/api/delete_document`, `/api/documents`) and edge cases (empty query, invalid mode, empty PDF, non-existent file):

```powershell
python test_api_and_edge_cases.py
```

---

## 📖 8. How to Use the Web Application

1. **Upload Documents**: Drag and drop any `.pdf` or `.txt` files into the left upload area.
2. **Build Indices**: Click `Build Retrieval Indices` to split into chunks, embed into ChromaDB, and build the BM25 sparse index.
3. **Select Mode**:
   - Click **FAST** for direct semantic similarity.
   - Click **HEAVY** for hybrid search and cross-encoder reranking.
   - Click **AUTO** for automated scoring and potential escalation.
4. **Ask a Question**: Type your query and click `Ask`.
5. **Inspect Citations & Reasoning**:
   - View the mode used and Auto decision explanation banner.
   - Expand `Retrieved Supporting Sources` to view source document names, page numbers, text snippets, and relevance scores.
6. **Document Management**: Click the `×` button next to any document to delete it from disk, purge its chunks from ChromaDB, and re-sync the BM25 index.

---

## ⚠️ 9. Known Limitations & Design Trade-Offs

1. **Cross-Encoder Latency**: Cross-Encoders compute full attention over all candidate pairs. While they deliver superior precision in HEAVY mode, they require slightly higher CPU time than FAST mode.
2. **Scanned Documents (OCR)**: Scanned PDFs without digital text layers require `rapidocr-onnxruntime`. If not installed, raw extracted text is indexed.
3. **Groq Rate Limits**: Groq free tier models have standard RPM/TPM limits. If rate limited, the backend displays a clean notification message.
