# Architecture

## Component overview

```mermaid
graph TB
    subgraph Client
        UI[Streamlit frontend]
        CURL[curl / any HTTP client]
    end

    subgraph API["FastAPI application"]
        ROUTES["routes.py<br/>/load · /query · /health · /stats"]
        SCHEMAS["schemas.py<br/>Pydantic validation"]
        ERRORS["main.py<br/>exception handlers"]
    end

    subgraph Core["Core pipeline"]
        RAG["rag.py<br/>RAGService"]
        CHUNK["chunking.py<br/>recursive splitter"]
        EMBED["embeddings.py<br/>Sentence Transformers"]
        STORE["vector_store.py<br/>MilvusStore"]
    end

    subgraph Extractors["Extractors (strategy)"]
        URL["url.py<br/>BeautifulSoup"]
        IMG["image.py<br/>Tesseract OCR"]
        PDF["pdf.py<br/>pdfplumber"]
        TXT["text.py"]
    end

    subgraph LLM["Providers (strategy)"]
        NIM["nvidia_nim.py"]
        OAI["openai_provider.py"]
        HF["huggingface.py<br/>local, no key"]
    end

    MILVUS[("Milvus<br/>Lite or server")]

    UI --> ROUTES
    CURL --> ROUTES
    ROUTES --> SCHEMAS
    ROUTES --> RAG
    ERRORS -.wraps.-> ROUTES

    RAG --> Extractors
    RAG --> CHUNK
    RAG --> EMBED
    RAG --> STORE
    RAG --> LLM

    STORE <--> MILVUS
```

**Layering rule:** `api` → `core` → (`extractors`, `llm`). Nothing lower imports anything higher, so every layer is testable on its own.

---

## Ingestion — `POST /load`

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant R as RAGService
    participant E as Extractor
    participant K as Chunker
    participant M as Embedder
    participant V as Milvus

    C->>A: POST /load (url | file | text)
    A->>A: exactly one source supplied?
    A->>A: size ≤ MAX_UPLOAD_MB?
    A->>R: load(source, source_type)

    R->>E: extract(source)
    Note over E: URL → BeautifulSoup<br/>Image → Tesseract OCR<br/>PDF → pdfplumber
    E-->>R: ExtractedDocument(text, metadata)

    R->>K: chunk(text)
    Note over K: paragraph → line → sentence → word<br/>with sentence-aligned overlap
    K-->>R: [Chunk]

    R->>M: embed_texts(chunks)
    Note over M: all-MiniLM-L6-v2<br/>384-dim, L2-normalised
    M-->>R: [vector]

    R->>V: insert(records) + flush
    V-->>R: insert_count
    R-->>A: LoadResult(doc_id, chunks_created, …)
    A-->>C: 200 JSON
```

The flush after insert matters: Milvus buffers writes, and without it a query issued immediately after a load can miss the rows just written.

---

## Retrieval — `POST /query`

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant R as RAGService
    participant M as Embedder
    participant V as Milvus
    participant L as LLM provider

    C->>A: POST /query {query, top_k, doc_ids?}
    A->>R: query(question, top_k, doc_ids)

    R->>M: embed_query(question)
    M-->>R: vector

    R->>V: search(vector, top_k, filter=doc_ids)
    V-->>R: hits ranked by cosine similarity
    R->>R: drop hits below SIMILARITY_THRESHOLD

    alt no hits survive
        R-->>A: "nothing relevant found" (LLM never called)
    else hits found
        R->>L: generate(question, passages)
        Note over L: NVIDIA NIM · OpenAI · local HF
        L-->>R: answer
        R-->>A: answer + cited sources
    end

    A-->>C: 200 JSON
```

Short-circuiting when nothing clears the threshold avoids paying for a call that could only hallucinate.

---

## Data model

One Milvus collection, `documents`, where each row is one chunk:

| Field | Type | Purpose |
|---|---|---|
| `id` | `INT64` | Auto-generated primary key |
| `doc_id` | `VARCHAR(64)` | Groups all chunks from one loaded source |
| `text` | `VARCHAR(65535)` | Chunk content, returned as a citation |
| `embedding` | `FLOAT_VECTOR(384)` | `AUTOINDEX`, `COSINE` metric |
| `source` | `VARCHAR(2048)` | Resolved URL or filename |
| `source_type` | `VARCHAR(16)` | `url` · `image` · `pdf` · `text` |
| `chunk_index` | `INT64` | Position within the source |
| `metadata` | `JSON` | Page number, title, OCR confidence, … |

`doc_id` is what makes scoped queries (`doc_ids` filter) and per-document deletion possible without a second table.

---

## Extension points

| To add… | Do this |
|---|---|
| A new source type | Subclass `BaseExtractor`, then register the extension in `extractors/registry.py` |
| A new LLM provider | Subclass `BaseLLMProvider`, then add it to `_PROVIDERS` in `llm/factory.py` |
| A different embedding model | Set `EMBEDDING_MODEL` + `EMBEDDING_DIMENSION`, then `DELETE /documents` to rebuild |
| A real Milvus cluster | Set `MILVUS_DB_URI=http://host:19530` — no code change |

Both extension points are one-line registrations because the registry and factory are the only places that know the concrete classes.
