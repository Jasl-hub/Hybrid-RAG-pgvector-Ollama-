# 📚 Docling RAG System — pgvector + Ollama

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline that ingests PDF/DOCX documents, chunks them semantically using [Docling](https://github.com/DS4SD/docling), stores dense + sparse vectors in PostgreSQL with [pgvector](https://github.com/pgvector/pgvector), and answers questions via a local LLM through [Ollama](https://ollama.com/).

Includes a built-in **dark-themed Web UI** for uploading documents, monitoring processing status, and chatting with your document knowledge base — all from the browser.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Web UI (localhost:8001)                      │
│          Upload docs · Chat · View indexed documents            │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │     FastAPI Backend     │  ← src/backend/main.py
              │       (Port 8001)       │
              └────────────┬───────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
  │  Doc Parser   │ │Hybrid Search │ │  LLM Service  │
  │  (Docling +   │ │ (Dense +     │ │  (Ollama /    │
  │  OCR)         │ │  Sparse RRF) │ │   Gemma)      │
  └──────┬───────┘ └──────┬───────┘ └──────┬───────┘
         │                │                │
         ▼                ▼                │
  ┌──────────────┐ ┌──────────────┐        │
  │  Embedder     │ │  Reranker    │        │
  │  (mxbai-      │ │  (Cross-     │        │
  │  embed-large) │ │   Encoder)   │        │
  └──────┬───────┘ └──────────────┘        │
         │                                 │
         ▼                                 │
  ┌──────────────────────────────┐         │
  │   PostgreSQL + pgvector       │         │
  │   (Dense vectors + tsvector)  │◄────────┘
  │   Docker Container            │
  └──────────────────────────────┘
```

### Pipeline Flow

1. **Document Upload** — Upload PDF/DOCX via the Web UI or `/api/v1/upload`
2. **Parsing** — Docling extracts text, tables, and structure with OCR support (RapidOCR)
3. **Chunking** — Hierarchical chunker splits into semantic chunks (150–1000 chars)
4. **Embedding** — mxbai-embed-large-v1 generates 1024-dim dense vectors
5. **Storage** — Chunks stored in PostgreSQL with dense vectors (pgvector) + sparse vectors (tsvector)
6. **Query** — User query triggers hybrid search (Dense + Sparse via Reciprocal Rank Fusion)
7. **Reranking** — Cross-encoder re-scores candidates for true relevance
8. **Generation** — Ollama (Gemma) generates an answer grounded in retrieved chunks with source citations

---

## 📋 Prerequisites

| Requirement        | Version / Details                        |
|--------------------|------------------------------------------|
| **Python**         | 3.9+                                     |
| **Docker Desktop** | Latest (for PostgreSQL + pgvector)       |
| **Ollama**         | Latest (for local LLM inference)         |
| **Git**            | For cloning the repository               |
| **GPU (optional)** | CUDA-compatible GPU speeds up embeddings |

### Models Required

| Model                             | Location                | Size     | Purpose           |
|-----------------------------------|-------------------------|----------|--------------------|
| mxbai-embed-large-v1              | `models/mixedbread-ai/` | ~640 MB  | Dense embeddings   |
| cross-encoder-ms-marco-MiniLM-L-6 | `models/reranker/`     | ~260 MB  | Reranking          |
| gemma:2b (via Ollama)             | Managed by Ollama       | ~1.4 GB  | Answer generation  |

---

## 🚀 Setup & Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd Rag_pgvector
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Docker (PostgreSQL + pgvector)

Make sure Docker Desktop is running, then:

```bash
docker compose -f docker/docker-compose.yml up -d
```

This starts a PostgreSQL 16 container with the pgvector extension.

### 5. Install the Ollama LLM

```bash
# Install Ollama from https://ollama.com/
# Then pull the Gemma model:
ollama pull gemma:2b

# Start the Ollama server:
ollama serve
```

### 6. Configure Environment

The `.env` file contains database credentials (already pre-configured):

```env
POSTGRES_USER=rag_user
POSTGRES_PASSWORD=rag_password
POSTGRES_DB=rag_db
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
```

Additional settings (models, chunk sizes, dimensions) are in `config/settings.yml`.

---

## ▶️ Running the Pipeline

### Single Command (Recommended)

Run the entire RAG pipeline from the project root:

```bash
python src/main.py
```

This will automatically:
1. ✅ Start PostgreSQL via Docker Compose (if not already running)
2. ✅ Wait for the database to become ready
3. ✅ Check that Ollama is running (warns if not)
4. ✅ Launch the FastAPI backend + Web UI on `http://localhost:8001`

### Manual Start (Alternative)

If you prefer to start services individually:

```bash
# Terminal 1 — Database
docker compose -f docker/docker-compose.yml up -d

# Terminal 2 — Ollama
ollama serve

# Terminal 3 — Backend
uvicorn src.backend.main:app --host 0.0.0.0 --port 8001 --reload
```

Then open **http://localhost:8001** in your browser.

---

## 🖥️ Web Interface

The built-in UI is served at `http://localhost:8001` and provides:

### Sidebar — Document Management
- **Drag & drop** or click-to-browse file upload (PDF, DOCX, images)
- **Live upload queue** with progress bars and processing status
- **Document list** showing all indexed documents with status badges (Ready / Processing / Error)
- **Delete** individual documents and their chunks from the database
- **Backend health indicator** (green dot when online)

### Chat Panel — Document Q&A
- **Conversation-aware** — maintains context across multiple turns
- **Source attribution** — shows which documents and pages were used for each answer
- **Quick-start chips** — pre-built queries to get started fast
- **Markdown rendering** — formatted responses with bold, code, lists, and blockquotes
- **Typing animation** — visual feedback while the LLM generates

---

## 📡 API Endpoints

Once running, the REST API is available at `http://localhost:8001/api/v1`.

| Method | Endpoint                    | Description                          |
|--------|-----------------------------|--------------------------------------|
| POST   | `/api/v1/upload`            | Upload a document (PDF, DOCX)        |
| POST   | `/api/v1/search`            | Query documents with RAG             |
| GET    | `/api/v1/documents`         | List all uploaded documents          |
| DELETE | `/api/v1/documents/{doc_id}`| Delete a document and its chunks     |
| GET    | `/api/v1/status/{doc_id}`   | Check document processing status     |
| GET    | `/health`                   | Health check                         |

### Example: Search Query

```bash
curl -X POST http://localhost:8001/api/v1/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is specific heat capacity?", "top_k": 5}'
```

---

## 📁 Project Structure

```
Rag_pgvector/
├── config/
│   ├── settings.yml                 # App config (models, DB, chunking)
│   └── prompts/
│       ├── rag_prompt.yml           # System prompt for RAG responses
│       └── query_expansion_prompt.yml
├── docker/
│   └── docker-compose.yml           # PostgreSQL + pgvector container
├── docs/                            # Sample documents for ingestion
├── models/
│   ├── mixedbread-ai/               # Local embedding model weights
│   └── reranker/                    # Local cross-encoder model weights
├── src/
│   ├── main.py                      # 🚀 Single entry point — runs full pipeline
│   ├── frontend/                    # 🖥️ Built-in Web UI
│   │   ├── index.html               # App shell (sidebar + chat layout)
│   │   ├── style.css                # Dark-themed design system
│   │   └── app.js                   # Upload, chat, and polling logic
│   └── backend/
│       ├── main.py                  # FastAPI app + static file serving
│       ├── api/
│       │   └── routes.py            # API endpoints (upload, search, etc.)
│       ├── core/
│       │   └── config.py            # Settings from .env + settings.yml
│       ├── db/
│       │   ├── models.py            # SQLAlchemy models (DocumentChunk)
│       │   └── session.py           # Async DB session management
│       └── services/
│           ├── doc_parser.py        # Docling-based document parsing + chunking
│           ├── embedder.py          # Dense vector generation (mxbai-embed)
│           ├── hybrid_search.py     # Dense + Sparse search with RRF fusion
│           ├── llm_service.py       # Ollama LLM integration (Gemma)
│           ├── query_expansion.py   # Query expansion (currently disabled)
│           └── reranker.py          # Cross-encoder reranking
├── .env                             # Database credentials
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 🔑 Key Use Cases

### 1. Technical Document Q&A
Upload technical manuals, research papers, or textbooks and ask domain-specific questions. The system retrieves relevant passages and generates cited answers.

### 2. Multi-Document Knowledge Base
Ingest multiple documents to build a searchable knowledge base. The hybrid search (Dense + Sparse) ensures both semantic understanding and keyword precision.

### 3. Scanned Document Processing
Docling's built-in OCR (via RapidOCR) handles scanned PDFs, making even image-based documents searchable.

### 4. Offline / Air-Gapped Deployment
All models (embedding, reranker, LLM) run locally. No internet connection or API keys required after initial setup.

### 5. Enterprise Document Search
With PostgreSQL as the vector store, the system is production-ready for enterprise use — supporting ACID transactions, backups, and standard SQL alongside vector search.

---

## ⚙️ Configuration Reference

### `config/settings.yml`

| Key                           | Default           | Description                   |
|-------------------------------|-------------------|-------------------------------|
| `app.name`                    | Docling RAG API   | Application name              |
| `app.version`                 | 1.0.0             | Application version           |
| `database.url`                | postgresql+asyncpg://... | Database connection URL |
| `vector_search.dimensions`    | 1024              | Embedding vector dimensions   |
| `vector_search.chunk_size`    | 400               | Target chunk size (chars)     |
| `vector_search.chunk_overlap` | 80                | Chunk overlap (chars)         |
| `embedding.model`             | mixedbread-ai     | Embedding model identifier    |
| `llm.model`                   | gemma:2b          | Ollama model name             |

### `.env`

| Variable           | Default      | Description           |
|--------------------|--------------|-----------------------|
| `POSTGRES_USER`    | rag_user     | PostgreSQL username   |
| `POSTGRES_PASSWORD`| rag_password | PostgreSQL password   |
| `POSTGRES_DB`      | rag_db       | PostgreSQL database   |
| `POSTGRES_HOST`    | localhost    | PostgreSQL host       |
| `POSTGRES_PORT`    | 5432         | PostgreSQL port       |

---

## 🛠️ Troubleshooting

| Issue                              | Solution                                                      |
|------------------------------------|---------------------------------------------------------------|
| `ModuleNotFoundError`              | Ensure you're running from the project root directory         |
| Database connection refused        | Check Docker is running: `docker ps`                          |
| Ollama model not found             | Run `ollama pull gemma:2b` and `ollama serve`                 |
| Embedding model fails to load      | Verify `models/mixedbread-ai/` contains all model files       |
| Out of memory during PDF parsing   | Large PDFs are auto-split into 10-page batches                |
| Upload fails with 500 error        | Check server logs for details; ensure Docker DB is accessible |
| Frontend shows "Backend offline"   | Backend is not running — start with `python src/main.py`      |


---
## 🤝 Contributing

🤝 Open to collaborations, feedback, and discussions — feel free to contribute or raise issues!

If you’d like to improve this project:
- Fork the repository
- Create a new branch (`feature/your-feature`)
- Make your changes
- Submit a pull request 🚀

💬 Have questions or suggestions? Open an issue — happy to help!

⭐ If you find this project useful, consider giving it a star!
