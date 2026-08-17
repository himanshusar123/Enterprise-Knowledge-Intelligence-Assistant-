# Enterprise Knowledge Intelligence Assistant (Advanced RAG Pipeline)

Welcome to the **Week 7 – Day 1 Hands-On Project**. This repository contains a fully functional, educational codebase for building and analyzing an **Enterprise-Grade Advanced RAG Pipeline** that retrieves and fuses information from multiple knowledge bases, applies hybrid search, reranks results using a Cross-Encoder simulator, and generates grounded responses.

---

## 🚀 Key Topics Covered in this Codebase

1. **Why Basic RAG Is Not Enough**: Solves issues like lost context, duplicate chunks, and lack of exact terminology matching.
2. **Advanced Chunking**: Side-by-side comparison of **Fixed-size**, **Recursive**, **Parent-Child**, and **Semantic** chunking.
3. **Multi-Source Knowledge Integration**: Unified interface for **unstructured files** (HR text policies), **structured tables** (IT tickets SQLite), and **semi-structured documents** (Product operations CSV).
4. **Hybrid Search (Sparse + Dense)**: Combines **BM25 keyword search** (sparse) and **Cosine Similarity Vector search** (dense).
5. **Reciprocal Rank Fusion (RRF)**: Merges sparse and dense search results using rank-based reciprocal score calculations.
6. **Cross-Encoder Reranking**: Simulates a Cross-Encoder model to compute joint query-context relevance, shifting the most accurate context to the top of the list.
7. **Grounded LLM Generation**: Synthesizes the final answer using retrieved blocks and outputs interactive, clickable citations.

---

## 🛠️ System Architecture

```text
                           [ USER QUERY ]
                                 │
                                 ▼
                         [ Query Router ]
                                 │
         ┌───────────────────────┼───────────────────────┐
         ▼                       ▼                       ▼
    [ HR Policies ]        [ IT SQL DB ]          [ Operations CSV ]
      Text files           SQLite tickets              ops_data
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 ▼
                     [ Raw Document Ingestion ]
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
       [ Sparse Retriever ]            [ Dense Retriever ]
          (BM25 Index)                 (Vector similarity)
                 │                               │
                 └───────────────┬───────────────┘
                                 ▼
                    [ Reciprocal Rank Fusion ]
                                 │
                                 ▼
                     [ Cross-Encoder Reranker ]
                                 │
                                 ▼
                     [ Context Window Selector ] (Top 5)
                                 │
                                 ▼
                     [ Grounded Generator ] (Gemini 1.5 Flash)
                                 │
                                 ▼
                        [ Answer + Citations ]
```

---

## 💻 Directory Structure

*   `backend/core/`
    *   [`chunking.py`](file:///C:/Users/Himanshu%20Sardana/.gemini/antigravity-ide/scratch/enterprise-knowledge-assistant/backend/core/chunking.py): Fixed, Recursive, Parent-Child, and Semantic chunking.
    *   [`router.py`](file:///C:/Users/Himanshu%20Sardana/.gemini/antigravity-ide/scratch/enterprise-knowledge-assistant/backend/core/router.py): Keyword & entity-based query routing.
    *   [`retrieval.py`](file:///C:/Users/Himanshu%20Sardana/.gemini/antigravity-ide/scratch/enterprise-knowledge-assistant/backend/core/retrieval.py): Integrators for HR files, SQLite, and CSV datasets.
    *   [`search.py`](file:///C:/Users/Himanshu%20Sardana/.gemini/antigravity-ide/scratch/enterprise-knowledge-assistant/backend/core/search.py): Vector Store index, BM25, and Reciprocal Rank Fusion.
    *   [`reranking.py`](file:///C:/Users/Himanshu%20Sardana/.gemini/antigravity-ide/scratch/enterprise-knowledge-assistant/backend/core/reranking.py): Relevance-scoring reranker comparing rank shifts.
    *   [`generation.py`](file:///C:/Users/Himanshu%20Sardana/.gemini/antigravity-ide/scratch/enterprise-knowledge-assistant/backend/core/generation.py): Grounded prompt generator (with fallback mock).
*   `backend/main.py`: FastAPI server setup exposing pipeline and sandbox endpoints.
*   `frontend/`: Beautiful, dark-themed HTML/CSS/JS dashboard visualizer.
*   `requirements.txt`: Python package requirements.

---

## ⚡ Quick Start

### 1. Prerequisites
Ensure you have **Python 3.10+** installed.

### 2. Setup Virtual Environment & Install Dependencies
Run the following commands in your workspace root:

```bash
# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On macOS/Linux:
source .venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### 3. Bootstrap Data Sources
Initialize the sample database, CSV, and text policies by running:
```bash
python backend/bootstrap_data.py
```
This will create:
*   `backend/data/tickets.db` (SQLite DB with support tickets)
*   `backend/data/ops_data.csv` (CSV log with inventory & product shipping statuses)
*   `backend/data/hr_policies/` (Text files containing travel, remote work, and benefits policies)

### 4. Start the Application Server
Run the FastAPI application with Uvicorn:
```bash
uvicorn backend.main:app --reload
```

### 5. Access the Web Dashboard
Open your web browser and navigate to:
**[http://localhost:8000](http://localhost:8000)**

---

## ⚙️ Advanced Settings: Connecting Gemini API
By default, the application runs in **Local Offline Mode** (using a NumPy-based TF-IDF vectorizer and a rule-based mock generator) so it executes instantly without external keys.

To run with **production-grade embeddings and real LLM answers**:
1. Open the sidebar in the Web Dashboard.
2. Expand the **Gemini API Key** section.
3. Paste your key (`AIzaSy...`) and click **Save Key**.
4. The system will switch to **Gemini API Active**, utilizing:
    *   `models/text-embedding-004` for dense vector search.
    *   `gemini-1.5-flash` for the grounded answer synthesis.

---

## 📖 Suggested Lesson Activities

### Activity 1: Compare Chunking Strategies (Sandbox Tab)
1. Paste a long document in the **Chunking Sandbox**.
2. Click **Simulate Splits**.
3. Inspect how:
    *   **Fixed-size** splits words in the middle of sentences.
    *   **Recursive** preserves paragraphs and sentence ends.
    *   **Parent-Child** links tiny child chunks to parent nodes.
    *   **Semantic** shifts boundaries depending on cosine similarity drops.

### Activity 2: Compare Ranks Before vs After Reranking (Dashboard Tab)
1. Enter query: *"What is the remote work equipment allowance, and are there any open network tickets in HR?"*
2. Execute the pipeline.
3. Scroll down to the **Cross-Encoder Reranking Shifts** table.
4. Review which document chunks jumped in ranking order (e.g. `+2` or `+3`) and identify how the Cross-Encoder corrected the initial reciprocal rank fusion (RRF) list.

---

## 📄 License
This codebase is intended solely for training and educational purposes during advanced GenAI sessions.
