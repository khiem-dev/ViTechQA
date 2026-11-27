# ViTechQA

**Vietnamese Technical Document Q&A** — a retrieval-augmented generation (RAG) system that answers questions over Vietnamese PDFs with source-grounded responses.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6B35)](https://www.trychroma.com/)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--m3-FFCC00)](https://huggingface.co/BAAI/bge-m3)
[![Groq](https://img.shields.io/badge/LLM-Groq-F55036)](https://groq.com/)
[![License](https://img.shields.io/badge/License-See%20repo-lightgrey)](LICENSE)

---

## Overview & Motivation

Vietnamese technical documents (curriculum catalogs, textbooks, datasheets) are long, poorly searchable PDFs. Keyword search misses paraphrases; generic chatbots hallucinate course rules, credit counts, and specs.

**ViTechQA** lets a user upload a PDF, indexes it locally, and answers questions **only from retrieved passages**. The design targets Vietnamese text: `pdfplumber` for layout-aware extraction, **BGE-M3** (multilingual 1024-d embeddings) for retrieval, and a grounded Groq prompt that refuses to invent facts when similarity is too low.

**Who it is for:** students, TAs, and engineers who need fast Q&A over a single Vietnamese technical PDF without sending the full document to a closed RAG SaaS.

---

## Architecture & Workflow

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐     ┌────────────┐
│  PDF upload │ ──▶ │  pdfplumber  │ ──▶ │ Recursive split │ ──▶ │  BGE-M3    │
│  (FastAPI)  │     │  text extract│     │ 512 chars / 50  │     │  embed     │
└─────────────┘     └──────────────┘     └─────────────────┘     └─────┬──────┘
                                                                       │
                                                                       ▼
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐     ┌────────────┐
│  Answer +   │ ◀── │  Groq LLM    │ ◀── │ Top-k retrieve  │ ◀── │ ChromaDB   │
│  sources    │     │  grounded    │     │ cosine + dist   │     │ HNSW index │
└─────────────┘     └──────────────┘     │ threshold 0.6   │     │ persistent │
                                         └─────────────────┘     └────────────┘
```

| Stage | Module | What happens |
| --- | --- | --- |
| **Input** | `main.py` `POST /upload`, `frontend/` | User uploads a PDF; file is stored under `uploads/`. |
| **Extract** | `src/loader.py` | `pdfplumber` reads each page; empty pages are skipped. |
| **Chunk** | `src/chunker.py` | `RecursiveCharacterTextSplitter` (512 / overlap 50) splits on `\n\n` → `\n` → `. ` → space. |
| **Embed** | `src/embedder.py` | `BAAI/bge-m3` encodes chunks (batch 32) and queries into 1024-d vectors. |
| **Index** | `src/vector_store.py` | Chroma `PersistentClient` (`./chroma_db`) with **cosine** HNSW. |
| **Retrieve** | `src/vector_store.py` `retrieve()` | Top-k neighbors; keep only distances **&lt; 0.6**; otherwise return a no-evidence fallback. |
| **Generate** | `src/generator.py` | Groq chat completion with a Vietnamese “answer only from context” prompt, `temperature=0.1`. |
| **Orchestrate** | `src/rag.py` `RAGPipeline` | Build or load index, then `ask()` → `{question, answer, sources}`. |
| **Serve** | `main.py` | FastAPI: `GET /health`, `POST /upload`, `POST /ask`. |

---

## Demo & Visuals

> **Add these artifacts before sharing the repo with recruiters.** Replace the placeholders below.

| Placeholder | What to capture | Why it matters |
| --- | --- | --- |
| `docs/demo.gif` | Full loop: pick PDF → Upload → ask a real question → answer appears | 10-second proof the product works |
| `docs/ui-upload.png` | Frontend upload panel after a successful index build | Shows the product, not just a notebook |
| `docs/ui-answer.png` | Answer box with a Vietnamese question + grounded reply | Evidence of language + RAG quality |
| `docs/architecture.png` | Export the ASCII diagram above (Excalidraw / draw.io) | Hiring managers scan diagrams first |
| `docs/retrieval-example.png` | Terminal or UI showing retrieved chunks vs. the question | Proves retrieval, not just “an LLM answered” |

```markdown
![Demo](docs/demo.gif)
![Architecture](docs/architecture.png)
```

---

## Key Features & Tech Stack

- **Upload-and-ask API** — ingest a PDF and query it without rebuilding a notebook session.
- **Vietnamese-aware retrieval** — BGE-M3 instead of English-only MiniLM-style models.
- **Hallucination guardrails** — cosine distance cutoff + prompt that forbids answering without context.
- **Persistent local index** — Chroma on disk so embeddings survive process restarts (load path in `RAGPipeline`).
- **Thin web UI** — static HTML/JS for a recruiter to click through locally.

| Layer | Choice | Why |
| --- | --- | --- |
| API | FastAPI + Uvicorn | Async uploads, typed `/ask` body, easy local demo |
| PDF | pdfplumber | Better tables and Vietnamese extraction than naive PyPDF |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | Structure-aware splits; overlap preserves sentence boundaries |
| Embeddings | `BAAI/bge-m3` | Strong multilingual dense retrieval (1024-d) |
| Vector DB | ChromaDB, cosine HNSW | Local, persistent, no extra server for an intern-scale demo |
| LLM | Groq (`openai/gpt-oss-120b`) | Fast inference; key via `GROQ_API_KEY` (not hardcoded) |
| Frontend | HTML / CSS / JS | Zero-build demo; talks to `http://127.0.0.1:8000` |

---

## Evaluation & Results

The repo does **not** yet ship an evaluation script or logged benchmark. Fill this table from a small gold set (10–20 questions on `data/Chuong_trinh_dao_tao.pdf`) before interviews.

| Metric | How to measure | Result (fill in) |
| --- | --- | --- |
| Retrieval hit@5 | Gold passage in top-5 chunks | `[X%]` |
| Grounded accuracy | Answer judged correct vs. PDF | `[X%]` |
| Refusal quality | Out-of-doc questions → “not in document” | `[X%]` |
| Index build time | One PDF, cold BGE-M3 | `[Y s]` |
| Query latency (p50) | Embed + retrieve + Groq | `[Y ms]` |
| Chunk count | After 512 / 50 split | `[N]` |

**Suggested eval method:** 15 questions (factoid, multi-hop, unanswerable) with expected snippets; log `distances` from Chroma; score hit@k and answer faithfulness manually or with an LLM-as-judge.

---

## Installation & Usage

### Prerequisites

- Python **3.10+**
- A [Groq](https://console.groq.com/) API key
- ~2 GB disk/RAM for the first `bge-m3` download

### 1. Clone

```bash
git clone https://github.com/khiem-dev/ViTechQA.git
cd ViTechQA
```

### 2. Virtual environment and dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configuration

```bash
cp .env.example .env   # create .env.example if missing; see below
```

`.env`:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Minimal `.env.example` (do not commit real keys):

```env
GROQ_API_KEY=
```

### 4. Run the API

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Health check: `GET http://127.0.0.1:8000/health` → `{"status":"ok"}`.

First request that imports `src.embedder` will download **BGE-M3**; wait until the process is ready.

### 5. Open the UI

In another terminal (or a simple static server):

```bash
cd frontend
python3 -m http.server 5500
```

Open [http://127.0.0.1:5500](http://127.0.0.1:5500), upload a PDF, then ask a question.

Sample documents in-repo: `data/Chuong_trinh_dao_tao.pdf`, `data/Chuong_1_Switch.pdf`.

### 6. API without the UI

```bash
# Index a PDF
curl -X POST http://127.0.0.1:8000/upload \
  -F "file=@data/Chuong_trinh_dao_tao.pdf"

# Ask
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"Điều kiện tốt nghiệp là gì?"}'
```

### 7. Pipeline-only (no server)

```bash
python -m src.rag
```

This builds an index from `data/Chuong_trinh_dao_tao.pdf` and runs three sample questions (requires `GROQ_API_KEY`).

---

## Project structure

```
ViTechQA/
├── main.py                 # FastAPI app: /health, /upload, /ask
├── requirements.txt
├── data/                   # Sample Vietnamese PDFs
├── frontend/               # Static upload + Q&A UI
│   ├── index.html
│   ├── app.js
│   └── style.css
└── src/
    ├── loader.py           # PDF → text
    ├── chunker.py          # text → chunks
    ├── embedder.py         # BGE-M3 encode
    ├── vector_store.py     # Chroma index + retrieve
    ├── generator.py        # Groq grounded generation
    └── rag.py              # RAGPipeline orchestrator
```

---

## Future Improvements

1. **Gold-set evaluation** — script hit@k, grounded accuracy, and p50 latency; commit a results table so claims are measurable.
2. **Multi-document collections** — isolate Chroma collections per file, persist across restarts, and cite page numbers in the UI (the API already returns `sources`).
3. **Safer ingestion** — validate PDF MIME type, sanitize upload filenames, pin dependency versions, and serve the frontend from FastAPI `StaticFiles` so the demo is one command.
