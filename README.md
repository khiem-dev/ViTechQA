# ViTechQA

**Vietnamese Technical Document Q&A** — a retrieval-augmented generation (RAG) system that answers questions over Vietnamese PDFs with source-grounded responses.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6B35)](https://www.trychroma.com/)
[![Sentence Transformers](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--m3-FFCC00)](https://huggingface.co/BAAI/bge-m3)
[![Groq](https://img.shields.io/badge/LLM-Groq-F55036)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview & Motivation

Vietnamese technical documents (curriculum catalogs, textbooks, datasheets) are long, poorly searchable PDFs. Keyword search misses paraphrases; generic chatbots hallucinate course rules, credit counts, and specs.

**ViTechQA** lets a user upload a PDF, indexes it locally, and answers questions **only from retrieved passages**. The design targets Vietnamese text: `pdfplumber` for layout-aware extraction, **BGE-M3** (multilingual 1024-d embeddings) for retrieval, and a grounded Groq prompt that refuses to invent facts when similarity is too low.

**Who it is for:** students, TAs, and engineers who need fast Q&A over a single Vietnamese technical PDF without sending the full document to a closed RAG SaaS.

> **Known limitations:**
> - Each `/upload` call deletes the existing ChromaDB collection and rebuilds it, so the system supports only one document at a time.
> - The `/ask` response includes `sources` (the retrieved chunk text) but does not yet return page numbers or the source filename.
> - The sample curriculum PDF (`data/Chuong_trinh_dao_tao.pdf`) is a scanned document with a noisy OCR text layer (missing/wrong Vietnamese diacritics and shifted table columns), which makes table-based questions harder than clean digital PDFs.
> - Evaluation numbers below are indicative results on a small 22-question sample over a single PDF, not a formal benchmark.

---

## Demo

### Grounded answer (web UI)

![Web UI grounded answer on Chuong_trinh_dao_tao.pdf](docs/ui-answer.png)

*Querying `data/Chuong_trinh_dao_tao.pdf` through the local web UI (`frontend/`) returns the grounded answer (`135 tín chỉ`).*

> **Note:** Because the sample curriculum PDF is a scanned document, the raw `sources` returned by `POST /ask` contain noisy OCR text (missing/misread Vietnamese diacritics and fragmented table lines).

### Out-of-scope refusal (web UI)

![Web UI refusal on out-of-scope question](docs/ui-refusal.png)

*An out-of-scope question (`"Thủ đô của nước Pháp là gì?"`) is refused (`"Tôi không tìm thấy thông tin này trong tài liệu."`) instead of hallucinating.*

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
| **Retrieve** | `src/vector_store.py` `retrieve()` | Top-k neighbors; keep only distances **< 0.6**; otherwise return a no-evidence fallback. |
| **Generate** | `src/generator.py` | Groq chat completion (`openai/gpt-oss-120b`) with a Vietnamese "answer only from context" prompt, `temperature=0.1`. |
| **Orchestrate** | `src/rag.py` `RAGPipeline` | Build or load index, then `ask()` → `{question, answer, sources}`. |
| **Serve** | `main.py` | FastAPI: `GET /health`, `POST /upload`, `POST /ask`. |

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

Evaluation set: **22 hand-written questions** over one 17-page **scanned** Vietnamese university curriculum PDF (`data/Chuong_trinh_dao_tao.pdf`, Khóa 2023, Trường ĐH KHTN ĐHQG-HCM, with an embedded OCR text layer).
Split: **16 answerable** (12 factoid · 4 multi-hop) and **6 unanswerable** (4 near-topic · 2 off-topic).

`hit@5` measures whether the gold chunk containing the answer (matched via `retrieval_keywords`, accent-insensitive) is retrieved within the top-5 chunks returned by ChromaDB. Manual grading criterion: an answer is marked correct (`manual_correct = 1`) **only when every piece of information asked for is accurate against the original PDF** — for example, Q15 is scored `0` because the learning outcome code is wrong due to OCR noise (`"CCTL1"` instead of `"CCT1.1"`). All numbers below are indicative results on this small sample, not a benchmark.

| Metric | Value | Notes |
| --- | --- | --- |
| Retrieval hit@5 | **68.8% (11/16)** | Gold chunk containing the answer appeared in top-5 retrieved chunks (answerable Qs) |
| Auto accuracy | **50.0% (8/16)** | All answer keywords matched (accent-insensitive) and no refusal |
| **Manual accuracy** | **56.2% (9/16)** | Human-verified against the PDF (`eval/results.csv`, column `manual_correct`) |
| Correct refusals | **100.0% (6/6)** | Unanswerable → model said "không tìm thấy" |
| False refusals | **25.0% (4/16)** | Answerable → model refused due to retrieval miss |
| Index build time | **29.1s** | PDF → ChromaDB (53 chunks; BGE-M3 model loading excluded) |
| Query latency p50 | **7.17s** | Embed + retrieve + Groq round-trip |
| Chunk count | **53** | After 512-char / 50-overlap split |

**To reproduce:**

```bash
# 1. Make sure .env contains GROQ_API_KEY=<your-key>
# 2. (Optional) Verify keyword specificity without calling Groq:
python eval_rag.py --check-keywords

# 3. Run evaluation (increase --sleep if Groq rate-limits you):
python eval_rag.py \
    --pdf data/Chuong_trinh_dao_tao.pdf \
    --questions eval/questions.json \
    --sleep 3

# 4. Open eval/results.csv, review answers against the PDF, and fill manual_correct (1 or 0).
# 5. Print final summary:
python eval_rag.py --results eval/results.csv --summary
```

**Observed failure modes (7/16 answerable questions wrong after manual review):**
- **Retrieval misses on table/OCR-corrupted rows (5 cases: Q06, Q08, Q10, Q11, Q14):** 4 resulted in honest false refusals (`"Tôi không tìm thấy..."`) and 1 (Q06) led the LLM to return a neighboring course code (`ETC00020` instead of `ETC10013`). Heavy OCR typos in course titles (e.g., `"2Nhập0 mÒôn trí tuệ"` for Q11, `"Phép luậtđại cương"` for Q08) degrade dense retrieval.
- **Noisy OCR values inside retrieved tables (2 cases: Q04, Q15):** Even when the gold chunk was retrieved (`hit@5 = 1`), OCR misread `10` as `15` in the thesis table row (Q04) and `CCT1.1` as `CCTL1` in the HK1 schedule (Q15), causing the grounded LLM to echo the corrupted OCR text.
- **Auto vs. manual difference (1 case: Q16):** Auto-scoring missed Q16 because the LLM wrote `"không được tính vào"` instead of `"không tính vào"`, which was confirmed correct on manual review.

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
cp .env.example .env
# Edit .env and set your Groq API key:
#   GROQ_API_KEY=gsk_...
```

### 4. Run the API

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Health check: `GET http://127.0.0.1:8000/health` → `{"status":"ok"}`.

First request that imports `src.embedder` will download **BGE-M3**; wait until the process is ready.

### 5. Open the UI

In another terminal:

```bash
cd frontend && python -m http.server 5500
```

Open [http://127.0.0.1:5500/](http://127.0.0.1:5500/), upload a PDF, then ask a question.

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
├── eval_rag.py             # Offline evaluation script
├── .env.example            # Template — copy to .env and add your key
├── LICENSE                 # MIT
├── data/                   # Sample Vietnamese PDFs
├── docs/                   # Web UI demo screenshots
├── eval/
│   ├── questions.json      # 22-question gold set for Chuong_trinh_dao_tao.pdf
│   └── results.csv         # Offline evaluation output with manual_correct review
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

1. **Multi-document collections** — isolate Chroma collections per file, persist across restarts, and cite page numbers + source filename in the response (the API already returns `sources` as chunk text).
2. **Safer ingestion** — validate PDF MIME type, sanitize upload filenames, pin dependency versions, and serve the frontend from FastAPI `StaticFiles` so the demo is one command.
3. **Longer context / re-ranking** — BGE-M3 supports sparse and multi-vector retrieval modes; a cross-encoder re-ranker before the LLM call could improve multi-hop accuracy.
