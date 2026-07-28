# Multi-Source RAG Pipeline

A retrieval-augmented generation service that extracts text from **URLs, images, and PDFs**, embeds it into **Milvus**, and answers natural-language questions about it through a **FastAPI** backend and a **Streamlit** frontend.

```
┌─────────┐
│   URL   │──► BeautifulSoup ──┐
├─────────┤                    │
│  Image  │──► Tesseract OCR ──┼──► Chunker ──► Sentence Transformers ──► Milvus
├─────────┤                    │    (overlap)    (all-MiniLM-L6-v2)      (COSINE)
│   PDF   │──► pdfplumber ─────┘                                             │
└─────────┘                                                                  │
                                                                             ▼
  Question ──► embed ──► top-k similarity search ──► prompt + context ──► LLM ──► Answer
                                                                                 + cited
                                                                                   sources
```

---

## Table of contents

- [Features](#features)
- [Quick start](#quick-start)
- [Getting a free API key](#getting-a-free-api-key)
- [Configuration](#configuration)
- [API reference](#api-reference)
- [Usage examples](#usage-examples)
- [Architecture](#architecture)
- [Testing](#testing)
- [Docker](#docker)
- [Troubleshooting](#troubleshooting)
- [Design decisions](#design-decisions)

---

## Features

| Capability | Implementation |
|---|---|
| **URL extraction** | `requests` + BeautifulSoup, strips nav/script/footer boilerplate, prefers `<main>`/`<article>` |
| **Image extraction** | Tesseract OCR with grayscale + autocontrast + upscale preprocessing, reports mean OCR confidence |
| **PDF extraction** | pdfplumber, page-aware with `[Page N]` markers and table rendering |
| **Text extraction** | Pasted text or `.txt`/`.md`/`.csv` uploads, multi-encoding tolerant |
| **Chunking** | Recursive splitter that prefers paragraph → line → sentence → word boundaries, with sentence-aligned overlap |
| **Embeddings** | Sentence Transformers `all-MiniLM-L6-v2` (384-dim), L2-normalised, batched |
| **Vector DB** | Milvus — embedded **Milvus Lite** by default (no Docker), or a Milvus server by changing one env var |
| **Generation** | **NVIDIA NIM**, **OpenAI GPT**, or **local Hugging Face Transformers** — swappable via one env var |
| **API** | FastAPI with `/load`, `/query`, plus health, stats, and document management |
| **Frontend** | Streamlit — upload panel, chat interface, retrieved-source inspector |
| **Errors** | Typed domain exceptions mapped to correct HTTP status codes, uniform `{error, detail, type}` envelope |
| **Observability** | Structured JSON logs, per-request latency header |

---

## Quick start

### Prerequisites

| Requirement | Why | Install |
|---|---|---|
| **Python 3.10+** | `milvus-lite` requires it | `uv python install 3.12` |
| **Tesseract** | OCR engine for image extraction | `brew install tesseract` (macOS) · `sudo apt-get install tesseract-ocr` (Debian/Ubuntu) |

Milvus needs **no installation** — Milvus Lite runs embedded from a local file.

### Install

```bash
git clone https://github.com/Aravindbalaji011-Projects/rag-pipeline.git
cd rag-pipeline

# Using uv (recommended — https://astral.sh/uv)
uv venv --python 3.12
uv pip install -e ".[dev]"

# Or with plain pip
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Configure

```bash
cp .env.example .env
```

The defaults work as-is **except** for the LLM key. Either:

- add a free NVIDIA NIM key (see [below](#getting-a-free-api-key)), **or**
- set `LLM_PROVIDER=huggingface` to run a local model with **no key at all**.

### Run

Two processes, two terminals:

```bash
# Terminal 1 — backend
make api        # or: uvicorn app.main:app --reload

# Terminal 2 — frontend
make ui         # or: streamlit run frontend/streamlit_app.py
```

| Service | URL |
|---|---|
| Streamlit UI | http://localhost:8501 |
| API docs (Swagger) | http://localhost:8000/docs |
| Health check | http://localhost:8000/health |

---

## Getting a free API key

### NVIDIA NIM — recommended (free, no credit card)

1. Go to **[build.nvidia.com](https://build.nvidia.com)**
2. Sign in with Google or email
3. Open any model — e.g. **`meta/llama-3.1-8b-instruct`**
4. Click **"Get API Key"** and copy the `nvapi-...` value
5. Put it in `.env`:

```env
LLM_PROVIDER=nvidia_nim
NVIDIA_API_KEY=nvapi-your-key-here
NVIDIA_MODEL=meta/llama-3.1-8b-instruct
```

NIM speaks the OpenAI chat-completions protocol, so it works through the standard `openai` SDK with only a `base_url` override.

### Local Hugging Face — zero key, fully offline

```env
LLM_PROVIDER=huggingface
HUGGINGFACE_MODEL=Qwen/Qwen2.5-0.5B-Instruct
```

Downloads ~1 GB on first run and answers on CPU in a few seconds. Answers are shorter and less nuanced than a hosted 8B model's — this option exists so the project never *depends* on a key.

### OpenAI — if you already have a paid key

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4o-mini
```

---

## Configuration

Every setting is an environment variable read from `.env`, validated by Pydantic at startup so a bad config fails immediately instead of on first request. Full list in [`.env.example`](.env.example); the ones you are most likely to touch:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `nvidia_nim` | `nvidia_nim` · `openai` · `huggingface` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Change `EMBEDDING_DIMENSION` to match |
| `EMBEDDING_DIMENSION` | `384` | Must equal the model's output size |
| `MILVUS_DB_URI` | `./data/milvus.db` | File path → Milvus Lite; `http://…` → Milvus server |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks; must be `< CHUNK_SIZE` |
| `DEFAULT_TOP_K` | `5` | Chunks retrieved per query |
| `SIMILARITY_THRESHOLD` | `0.0` | Cosine floor; `0.0` disables. See *Hybrid retrieval* below |
| `RELATIVE_SCORE_FLOOR` | `0.0` | Drop chunks below this fraction of the best hit; `0.0` disables |
| `HYBRID_RETRIEVAL` | `true` | Fuse dense vector search with a BM25 keyword index |
| `RETRIEVAL_CANDIDATES` | `30` | Candidates per leg before fusion |
| `ENTITY_CARD` | `true` | Store one extra chunk per source labelling its contact details |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `TESSERACT_CMD` | *(auto)* | Set only if `tesseract` is not on `PATH` |

### Switching to a real Milvus server

```bash
docker compose up -d milvus-standalone
# then in .env:
MILVUS_DB_URI=http://localhost:19530
```

No code changes — the `MilvusClient` API is identical for both.

---

## API reference

### `POST /load`

Ingest one source. Send **exactly one** of `url`, `file`, or `text` as `multipart/form-data`.

| Field | Type | Notes |
|---|---|---|
| `url` | string | Web page to scrape |
| `file` | file | `.pdf` · `.jpg` `.jpeg` `.png` `.bmp` `.tiff` `.webp` `.gif` · `.txt` `.md` `.csv` |
| `text` | string | Raw text to index directly |

**Response `200`**

```json
{
  "doc_id": "3f2a9c1e8b7d4a6f9e0c1b2a3d4e5f60",
  "source": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
  "source_type": "url",
  "chunks_created": 14,
  "characters_extracted": 9821,
  "elapsed_ms": 1832,
  "metadata": { "title": "Retrieval-augmented generation - Wikipedia" }
}
```

### `POST /query`

```json
{
  "query": "What problem does RAG solve?",
  "top_k": 5,
  "doc_ids": ["3f2a9c1e..."],
  "temperature": 0.2
}
```

Only `query` is required. `doc_ids` scopes retrieval to specific loaded sources.

**Response `200`**

```json
{
  "query": "What problem does RAG solve?",
  "answer": "RAG grounds a language model's output in retrieved documents, which reduces hallucination [1] and lets the model use information added after training [2].",
  "sources": [
    {
      "text": "Retrieval-augmented generation (RAG) is a technique that…",
      "score": 0.8241,
      "source": "https://en.wikipedia.org/wiki/Retrieval-augmented_generation",
      "source_type": "url",
      "doc_id": "3f2a9c1e8b7d4a6f9e0c1b2a3d4e5f60",
      "chunk_index": 0,
      "metadata": { "chunk_characters": 782 }
    }
  ],
  "model": "meta/llama-3.1-8b-instruct",
  "provider": "nvidia_nim",
  "elapsed_ms": 1420,
  "usage": { "prompt_tokens": 1204, "completion_tokens": 88, "total_tokens": 1292 }
}
```

### Other endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Milvus, embedding model, and LLM provider status |
| `GET` | `/stats` | Collection statistics (chunk and document counts) |
| `GET` | `/documents` | List loaded sources |
| `DELETE` | `/documents/{doc_id}` | Delete one source's chunks |
| `DELETE` | `/documents` | Drop the whole collection |

### Error format

Every error returns the same envelope:

```json
{
  "error": "No readable text found at the URL.",
  "detail": "The page is likely rendered client-side with JavaScript.",
  "type": "extraction_error"
}
```

| Status | Meaning |
|---|---|
| `400` | No source, or more than one source, supplied |
| `413` | Upload exceeded `MAX_UPLOAD_MB` |
| `415` | Unsupported file extension |
| `422` | Request failed schema validation, or extraction produced no text |
| `502` | LLM provider unreachable, unauthenticated, or rate-limited |
| `503` | Milvus or the embedding model unavailable |

---

## Usage examples

```bash
# Load a web page
curl -X POST http://localhost:8000/load -F "url=https://en.wikipedia.org/wiki/Milvus_(vector_database)"

# Load a PDF
curl -X POST http://localhost:8000/load -F "file=@report.pdf"

# Load an image (OCR)
curl -X POST http://localhost:8000/load -F "file=@screenshot.png"

# Load raw text
curl -X POST http://localhost:8000/load -F "text=Milvus is an open-source vector database."

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Milvus used for?", "top_k": 5}'

# Inspect state
curl http://localhost:8000/health
curl http://localhost:8000/stats
curl http://localhost:8000/documents

# Clean up
curl -X DELETE http://localhost:8000/documents
```

`scripts/demo.sh` runs this whole sequence end to end.

---

## Architecture

```
app/
├── main.py                 FastAPI app: lifespan warm-up, middleware, error handlers
├── config.py               Pydantic settings, validated at import time
├── api/
│   ├── routes.py           /load /query /health /stats /documents
│   └── schemas.py          Request + response models (drive the OpenAPI spec)
├── extractors/             ← strategy pattern, one class per source type
│   ├── base.py             BaseExtractor ABC → ExtractedDocument
│   ├── url.py  image.py  pdf.py  text.py
│   └── registry.py         extension → extractor resolution
├── core/
│   ├── chunking.py         recursive splitter with sentence-aligned overlap
│   ├── embeddings.py       cached, thread-safe Sentence Transformers wrapper
│   ├── vector_store.py     Milvus collection lifecycle, insert, search, stats
│   └── rag.py              RAGService — the one seam between API and pipeline
├── llm/                    ← strategy pattern, one class per provider
│   ├── base.py             BaseLLMProvider ABC + prompt construction
│   ├── openai_compatible.py  shared client for OpenAI-wire providers
│   ├── nvidia_nim.py  openai_provider.py  huggingface.py
│   └── factory.py          LLM_PROVIDER → provider instance
└── utils/                  structured JSON logging, typed exceptions
```

**Layering rule:** `api` → `core` → (`extractors`, `llm`). Nothing lower ever imports something higher, so each layer is testable in isolation.

See [`docs/architecture.md`](docs/architecture.md) for sequence diagrams.

### Milvus schema

| Field | Type | Purpose |
|---|---|---|
| `id` | `INT64` | Primary key, auto-generated |
| `doc_id` | `VARCHAR(64)` | Groups chunks from one source; enables scoped query and delete |
| `text` | `VARCHAR(65535)` | The chunk itself, returned as a citation |
| `embedding` | `FLOAT_VECTOR(384)` | `AUTOINDEX`, `COSINE` metric |
| `source` | `VARCHAR(2048)` | Resolved URL or filename |
| `source_type` | `VARCHAR(16)` | `url` · `image` · `pdf` · `text` |
| `chunk_index` | `INT64` | Position within the source |
| `metadata` | `JSON` | Page number, page title, OCR confidence, … |

---

## Testing

```bash
make test                      # or: pytest
pytest -m "not integration"    # skip tests needing network or Tesseract
pytest --cov=app               # coverage report
make lint                      # ruff
```

The API tests use FastAPI's `TestClient` with a temporary Milvus Lite database and a stub LLM provider, so they run offline and cost nothing.

---

## Docker

```bash
docker compose up --build            # API :8000 + Streamlit :8501, Milvus Lite embedded
docker compose --profile server up   # additionally run a real Milvus standalone
```

Tesseract is installed inside the image, so OCR works without host setup.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Tesseract OCR is not installed` | `brew install tesseract`, or set `TESSERACT_CMD=/opt/homebrew/bin/tesseract` in `.env` |
| `NVIDIA_API_KEY is not set` | Add the key, or set `LLM_PROVIDER=huggingface` to run without one |
| `No extractable text found in the PDF` | The PDF is a scan with no text layer. Export its pages as PNGs and upload those so they go through OCR |
| `No readable text found at the URL` | The page renders client-side via JavaScript; BeautifulSoup only sees the initial HTML |
| `Embedding dimension mismatch` | `EMBEDDING_MODEL` and `EMBEDDING_DIMENSION` disagree. Fix both, then `DELETE /documents` to rebuild the collection |
| `Existing collection has a different embedding dimension` | You changed embedding models. `DELETE /documents` to drop and recreate |
| First request is slow | The embedding model (~90 MB) downloads on first use; it is cached and warmed at startup afterwards |
| Rate limit or quota exceeded | NIM free credits exhausted — switch to `LLM_PROVIDER=huggingface` |

---

## Design decisions

**Milvus Lite by default.** Running Milvus standalone needs Docker and ~2 GB of RAM. Milvus Lite is the same `MilvusClient` API against a local file, so the project clones and runs anywhere, while `MILVUS_DB_URI=http://…` switches to a real cluster without touching code. `docker-compose.yml` includes the server path for anyone who wants it.

**Providers behind an interface.** The task permits GPT, Hugging Face, or NVIDIA NIM. Implementing all three behind `BaseLLMProvider` costs little — NIM and OpenAI share one OpenAI-compatible client — and it means the reviewer can run the project with whatever credential they happen to have, including none.

**Cosine similarity on normalised vectors.** Embeddings are L2-normalised at encode time and the index uses `COSINE`, so scores land in a comparable `0…1` range across models. That makes `SIMILARITY_THRESHOLD` meaningful rather than model-specific — though it now ships disabled, for the reason below.

**Hybrid retrieval, because dense search cannot see literals.** Embeddings compress away surface detail, so a question whose answer is a *literal* — an identifier, a version, a phone number — has almost nothing to match on. Measured on real resumes, the contact line scores ~0.01 cosine against "What is the phone number?" while unrelated prose about the candidate's projects scores ~0.07: the answer ranks last, and a `0.15` absolute floor then discarded every chunk, so the service confidently reported that a resume containing a phone number contained none.

Three changes address that, in `app/core/retrieval.py` and `app/core/entities.py`:

- **BM25 fused with the vector search.** Keyword matching has the opposite bias to embeddings — exact on literals, blind to paraphrase — so running both covers each one's gap. The two rankings are combined with Reciprocal Rank Fusion, which fuses *ranks* rather than scores and so needs no normalisation constant to reconcile unbounded BM25 sums with bounded cosines.
- **Entity cards.** Neither retriever can match a word the document never uses: a resume writes `+91 93845 01441`, never "my phone number is …". Each ingested source therefore gets one extra synthetic chunk that restates the contact details it contains in the words people ask with. This is what moves the answer from rank 4 at 0.014 to rank 1 at 0.40.
- **Score floors off by default.** A cutoff tuned for prose silently deletes correct answers of this shape. Ranking decides what reaches the model; the system prompt handles grounding. Both floors remain available for corpora that need a hard gate.

**Retrieval failure is not an LLM call.** When retrieval returns nothing at all — an empty collection, or a `doc_ids` filter matching no chunks — `/query` returns a plain "nothing relevant was found" instead of prompting the model with empty context. Cheaper, faster, and it cannot hallucinate.

**Overlapping, boundary-aware chunks.** Fixed-width splitting cuts sentences in half and strands answers across boundaries. The splitter prefers paragraph → line → sentence → word breaks, and each chunk's overlap starts at a sentence or word boundary rather than mid-token.

**Warm-up at startup, not first request.** The embedding model takes seconds to load. `lifespan` loads it during boot and logs — but does not fail on — errors, so `/health` stays available to report exactly what is broken.

---

## License

MIT — see [LICENSE](LICENSE).
