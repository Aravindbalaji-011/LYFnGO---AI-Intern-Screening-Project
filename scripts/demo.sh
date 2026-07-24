#!/usr/bin/env bash
# End-to-end walkthrough of the API.
#
# Prerequisite: the backend is running (`make api`).
# Usage: ./scripts/demo.sh [API_URL]

set -euo pipefail

API="${1:-http://localhost:8000}"

blue() { printf '\n\033[1;34m▸ %s\033[0m\n' "$1"; }
fail() { printf '\n\033[1;31m✗ %s\033[0m\n' "$1" >&2; exit 1; }

command -v jq >/dev/null 2>&1 || fail "jq is required. Install it with: brew install jq"

blue "1. Health check"
curl -fsS "$API/health" | jq '{status, provider: .llm.provider, model: .llm.model, milvus: .milvus.mode}' \
  || fail "Backend is not reachable at $API. Start it with: make api"

blue "2. Load a web page (BeautifulSoup)"
curl -fsS -X POST "$API/load" \
  -F "url=https://en.wikipedia.org/wiki/Retrieval-augmented_generation" \
  | jq '{doc_id, source_type, chunks_created, characters_extracted, elapsed_ms}'

blue "3. Load raw text"
curl -fsS -X POST "$API/load" \
  -F "text=Milvus is an open-source vector database designed for embedding similarity search. It supports HNSW and IVF indexes and scales to billions of vectors." \
  | jq '{doc_id, source_type, chunks_created}'

blue "4. Collection statistics"
curl -fsS "$API/stats" | jq

blue "5. Ask a question"
curl -fsS -X POST "$API/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval-augmented generation and what problem does it solve?", "top_k": 5}' \
  | jq '{answer, provider, model, elapsed_ms, sources: [.sources[] | {score, source, chunk_index}]}'

blue "6. List loaded documents"
curl -fsS "$API/documents" | jq

blue "7. Error handling — no source supplied (expect HTTP 400)"
curl -sS -o /dev/null -w 'HTTP %{http_code}\n' -X POST "$API/load"

blue "8. Error handling — unsupported file type (expect HTTP 415)"
echo "dummy" > /tmp/rag-demo.zip
curl -sS -X POST "$API/load" -F "file=@/tmp/rag-demo.zip" | jq '{error, type}'
rm -f /tmp/rag-demo.zip

printf '\n\033[1;32m✓ Demo complete.\033[0m Clear the index with:\n'
printf '   curl -X DELETE %s/documents\n\n' "$API"
