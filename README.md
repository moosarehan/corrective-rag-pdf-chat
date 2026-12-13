# PDF CRAG: Corrective RAG for your PDFs

Ask questions across a workspace of PDFs and get **cited answers**. Answers come from your PDFs when they hold the evidence, and fall back to the web when they don't. It is built on the **Corrective Retrieval-Augmented Generation (CRAG)** pattern: every retrieved passage is graded before it is used, and the grade decides where the evidence comes from.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C)
![Qdrant](https://img.shields.io/badge/Qdrant-hybrid%20search-DC244C)
![NVIDIA](https://img.shields.io/badge/NVIDIA-Nemotron-76B900?logo=nvidia&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)

---

## Features

- **Corrective routing**: an LLM grades every retrieved chunk. Each question is routed as **CORRECT** (PDF only), **AMBIGUOUS** (PDF plus web) or **INCORRECT** (web only).
- **Hybrid retrieval**: dense NVIDIA embeddings and BM25 sparse vectors in Qdrant, fused with Reciprocal Rank Fusion.
- **High-quality PDF ingestion**: Docling layout analysis, table recognition and OCR, then heading-aware chunks that keep page provenance.
- **Sentence-level refinement**: each source is split into sentences, and only the sentences useful for the question are kept.
- **Grounded, cited answers**: every claim is cited as `[S1]`, `[S2]`…, citations are checked against the evidence supplied, and the model says "insufficient evidence" instead of guessing.
- **Multi-turn chat with memory**: follow-up questions are rewritten into standalone questions, and LangGraph checkpoints make conversations persistent and retries idempotent.
- **Streaming UI**: a React chat app ("Folio") with live stage updates, draft streaming, source viewer and a "How this was answered" panel.
- **Fast**: grading and refinement run in parallel, so typical answers take **5–20 s**.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Rewrite follow-up<br/>into standalone question]
    R --> S[Hybrid search<br/>dense + BM25, RRF]
    S --> E[Grade every chunk<br/>in parallel, 0-1]
    E -->|any score > 0.70| C[CORRECT]
    E -->|scores 0.30-0.70| A[AMBIGUOUS]
    E -->|all < 0.30 or none| I[INCORRECT]
    C --> F[Refine: keep useful<br/>sentences only]
    A --> W[Rewrite query<br/>+ Tavily web search]
    I --> W
    W --> F
    F --> G[Generate cited answer<br/>Nemotron Ultra]
```

| Highest local relevance score | Verdict | Evidence given to the generator |
|---|---|---|
| Any chunk above **0.70** | **CORRECT** | Relevant PDF passages (chunks scoring ≥ 0.30) |
| All chunks below **0.30**, or nothing retrieved | **INCORRECT** | Useful web evidence |
| Anything in between | **AMBIGUOUS** | Retained PDF passages **and** useful web excerpts |

Web fallback is **off by default** and can be enabled per question. With web disabled, the system answers from whatever local evidence survives, or abstains.

## Models

Every model call goes through the [NVIDIA API catalog](https://build.nvidia.com/models), which is OpenAI-compatible.

| Role | Default model | Why |
|---|---|---|
| Final answer | `nvidia/nemotron-3-ultra-550b-a55b` | NVIDIA's strongest text model |
| Grading, sentence filtering, query rewriting | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Many small structured calls; about 3× faster than Ultra |
| Embeddings | `nvidia/nemotron-3.5-embed-1b` (2048-dim) | Asymmetric query/passage embeddings, about 1.5 s per call |

Nemotron's "thinking" mode is disabled by default (`ENABLE_THINKING=false`), because it adds latency to every short JSON call. `nemotron-3.5-embed-8b` is a stronger embedder, but on the hosted API it took 30–40 s per request.

## Tech stack

| Layer | Tools |
|---|---|
| API | FastAPI, Uvicorn, Pydantic Settings |
| Orchestration | LangGraph (`StateGraph`, `AsyncSqliteSaver` checkpoints) |
| Vector store | Qdrant (local mode), dense and sparse named vectors, RRF fusion |
| Ingestion | Docling (layout, TableFormer, RapidOCR), HybridChunker |
| Models | NVIDIA Nemotron (chat and embeddings) |
| Web search | Tavily |
| Storage | SQLite (workspaces, documents, threads, turns) |
| Frontend | React 19, Vite 6, Tailwind CSS 4, react-markdown |

## Project structure

```
pdf-crag/
├── app/
│   ├── main.py          # FastAPI app: workspaces, documents, threads, messages, streaming
│   ├── graph.py         # LangGraph CRAG pipeline (rewrite → retrieve → grade → web → refine → generate)
│   ├── providers.py     # NVIDIA chat and embedding client, Tavily search, structured-output schemas
│   ├── index.py         # Docling PDF reader and Qdrant hybrid index
│   ├── settings.py      # All configuration (read from .env)
│   └── streaming.py     # Per-request event sink for server-sent events
├── frontend/            # React chat UI (Folio)
│   ├── src/             # main.jsx, api.js, style.css
│   └── tests/           # Playwright browser flow
├── tests/               # Pytest suite (simulated models, real Qdrant/LangGraph/SQLite)
├── examples/
│   ├── route_check.py           # Live route test: CORRECT / AMBIGUOUS / INCORRECT questions
│   ├── route-check-results.json # Results from a live NVIDIA run
│   ├── sample-rag-evidence.pdf  # Small sample PDF with text, table and image
│   └── memory-qa/               # Multi-turn memory benchmark and its write-up
├── .env.example
└── pyproject.toml
```

## Getting started

### Prerequisites
- Python **3.11 or 3.12**
- Node.js **18+**
- An **NVIDIA API key** from [build.nvidia.com](https://build.nvidia.com)
- Optional: a **Tavily API key** from [tavily.com](https://tavily.com) for web fallback

### 1. Backend

```powershell
git clone https://github.com/moosarehan/pdf-crag.git
cd pdf-crag

python -m venv .venv
.venv\Scripts\python -m pip install uv
.venv\Scripts\uv pip install --python .venv\Scripts\python.exe -r pyproject.toml --extra ingestion --extra test

Copy-Item .env.example .env      # then set NVIDIA_API_KEY (and TAVILY_API_KEY)
$env:HF_HOME = (Join-Path (Get-Location) 'data\model-cache')
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

On macOS and Linux, use `.venv/bin/...` and `export HF_HOME=$PWD/data/model-cache`.

> **Note:** environment variables take priority over `.env`. If your machine already sets `DATA_DIR` globally (for another project), override it for this shell first, for example with `$env:DATA_DIR='data\nvidia'`.

The first PDF upload downloads the Docling layout, table and OCR models into `data/model-cache`. Conversion runs on the CPU and can take a while for long PDFs.

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

| URL | What |
|---|---|
| http://127.0.0.1:3000 | Chat app (Vite proxies `/api` to the backend) |
| http://127.0.0.1:8000/docs | Interactive API docs |
| http://127.0.0.1:8000/health | Health check |

In the app: create a workspace, upload PDFs from the **Library**, turn on **Web fallback** if you want it, and ask away. Open **"How this was answered"** under any answer to see the route, relevance scores and sources.

## Configuration

All settings live in `.env`. See [`.env.example`](.env.example).

| Variable | Default | Description |
|---|---|---|
| `NVIDIA_API_KEY` | (none) | **Required.** NVIDIA API catalog key |
| `TAVILY_API_KEY` | (none) | Web fallback key (optional) |
| `CHAT_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b` | Writes the final answer |
| `GRADER_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Grading, filtering and query rewriting |
| `EMBEDDING_MODEL` / `DIMENSIONS` | `nvidia/nemotron-3.5-embed-1b` / `2048` | Dense embeddings |
| `ENABLE_THINKING` | `false` | Turn Nemotron reasoning on or off |
| `DATA_DIR` | `data` (`.env.example` sets `data/nvidia`) | SQLite, Qdrant and uploaded PDFs |
| `RETRIEVAL_K` | `4` | Chunks graded per question |
| `LOWER_THRESHOLD` / `UPPER_THRESHOLD` | `0.30` / `0.70` | CRAG routing thresholds |
| `WEB_LIMIT` | `5` | Web results per search |
| `TOKEN_BUDGET` | `256` | Max tokens per chunk |
| `MAX_FILES` / `MAX_FILE_BYTES` | `8` / `25000000` | Upload limits |

> Changing the embedding model, dimensions, chunker or BM25 settings changes the index signature. Use a fresh `DATA_DIR` and re-upload your PDFs.

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/api/workspaces` | Create a workspace |
| `GET` / `POST` | `/api/workspaces/{w}/documents` | List or upload PDFs (multipart `files`) |
| `DELETE` | `/api/workspaces/{w}/documents/{id}` | Remove a PDF |
| `GET` / `POST` | `/api/workspaces/{w}/threads` | List or create chats |
| `GET` | `/api/workspaces/{w}/threads/{t}/messages` | Chat transcript |
| `POST` | `/api/workspaces/{w}/threads/{t}/messages` | Ask a question |
| `POST` | `/api/workspaces/{w}/threads/{t}/messages/stream` | Ask with server-sent events |
| `POST` | `/api/workspaces/{w}/questions` | One-shot question in a new chat |

Example request body:

```json
{
  "client_message_id": "turn-1",
  "question": "What does the WEF project for job creation by 2030?",
  "allow_web": true,
  "debug": true,
  "document_ids": null
}
```

The response includes `answer`, `answer_status` (`answered`, `partial` or `insufficient_evidence`), cited `sources`, the `verdict` (route), `web_status`, and, with `debug`, per-chunk relevance and RRF scores. Reusing a `client_message_id` with the same body is idempotent; reusing it with a different body returns `409`.

## Testing

```powershell
# Unit and integration tests: simulated models, real Qdrant, LangGraph and SQLite
.venv\Scripts\python -m pytest -q

# Optional: real Docling conversion smoke test
$env:DOCLING_SMOKE = '1'; .venv\Scripts\python -m pytest -v tests/test_provenance.py

# Live route check against a running server (uses your NVIDIA and Tavily keys)
.venv\Scripts\python examples/route_check.py http://127.0.0.1:8000 <workspace_id>
```

### Live results (NVIDIA Nemotron, web fallback on)

Seven questions against a 15-page report on AI and the labour market. Full output: [`examples/route-check-results.json`](examples/route-check-results.json).

| Question type | Expected → actual route | Time | Answer |
|---|---|---|---|
| WEF jobs created and displaced by 2030 | CORRECT → CORRECT | 6.8 s | ✅ 170M created, 92M displaced |
| AI-cited US job cuts in 2025 | CORRECT → CORRECT | 6.9 s | ✅ 54,836 |
| Mercer worker-concern survey | CORRECT → CORRECT | 7.2 s | ✅ 28% → 40%, 12,000 surveyed |
| IMF exposure vs Goldman Sachs estimate | AMBIGUOUS → AMBIGUOUS | 20.8 s | ✅ PDF and web combined (partial) |
| EU AI Act timeline and fines | AMBIGUOUS → AMBIGUOUS | 10.1 s | ✅ PDF and web combined |
| 2022 FIFA World Cup final | INCORRECT → INCORRECT | 8.1 s | ✅ Argentina, 4–2 on penalties |
| Boiling point of water (°F) | INCORRECT → INCORRECT | 9.8 s | ✅ 212 °F |

## Design notes and limits

- **Single-user, single-process.** There is no authentication. Keep the server on `127.0.0.1` unless you add access control. Run one Uvicorn worker per data directory.
- **Safe indexing.** A document is published as indexed only after every vector upsert succeeds. Identical PDF bytes within a workspace are deduplicated. On startup, interrupted uploads are cleaned up and missing vectors are re-embedded from stored chunks.
- **Citation checks** confirm that cited IDs exist in the supplied evidence. They do not verify claim-level entailment.
- The relevance grader is an LLM adaptation of the trained evaluator in the [CRAG paper](https://arxiv.org/abs/2401.15884) (Yan et al., 2024).

## License

No license has been chosen yet. All rights reserved by the author unless a license is added.
