# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Backend
```bash
cd backend
source venv/bin/activate
uvicorn main:app --reload --port 8000
```

### Frontend
```bash
cd frontend/religious-chatbot
npm install
npm run dev        # dev server at http://localhost:5173
npm run build      # production build
npm run lint       # ESLint
```

### Useful API calls during development
```bash
curl http://localhost:8000/health
curl http://localhost:8000/memory
curl -X POST http://localhost:8000/prepare/Islam
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What is enlightenment?","religion":"Buddhism","language":"en"}'
```

No test suite is currently configured for backend or frontend.

## Environment Variables

**`backend/.env`**
```
GROQ_API_KEY=        # required — LLM inference via Groq
FRONTEND_URL=        # CORS allowlist for production
NOTION_TOKEN=        # optional — feedback collection
NOTION_DB_ID=        # optional — feedback collection
```

**`frontend/religious-chatbot/.env.local`**
```
VITE_API_URL=http://localhost:8000
```

## Architecture

This is a **RAG (Retrieval-Augmented Generation) chatbot** that answers questions strictly from religious scripture. It supports Buddhism, Christianity, Hinduism, Islam, and Judaism in English, Sinhala, and Tamil.

**Core constraint**: The LLM must answer *only* from retrieved `[Source: ...]` context — never from training knowledge. Persona prompts enforce this for every religion/language combination.

### Request Flow

```
User question (any language)
  → language detection (Unicode ranges for Sinhala/Tamil)
  → input moderation (Groq LLM)
  → translate to English if needed (deep-translator / Google Translate)
  → FAISS semantic search → top-K scripture chunks from SQLite
  → Groq LLM generates answer using retrieved context + persona prompt
  → translate answer back to original language if needed
  → output moderation
  → return answer + source citations
```

### Backend modules (`backend/`)

| File | Role |
|------|------|
| `main.py` | FastAPI app — routes, background religion loading, memory eviction |
| `retrieve.py` | FAISS search + SQLite chunk lookup; loads one religion at a time |
| `rag_answer.py` | Persona prompts (per religion × language), moderation, Groq LLM calls |
| `data_fetcher.py` | Downloads FAISS index + SQLite DB from HuggingFace at runtime |
| `translator.py` | Wraps deep-translator; handles long text by sentence-splitting |

### Memory model (critical)

Only **one religion** can be in RAM at a time (target: 350 MB on Render free tier). `retrieve.py` calls `_unload_religion()` before loading a new one — closes SQLite, deletes FAISS index, runs `gc.collect()` + `malloc_trim(0)`. Buddhism and Christianity load at startup; all others load on-demand via `POST /prepare/{religion}`.

### Embeddings

The backend uses `sentence-transformers/all-MiniLM-L6-v2` exported to **ONNX** (no PyTorch). This keeps the embedding model at ~45 MB vs 500 MB+. The ONNX runtime handles inference in `retrieve.py`.

### Language-aware retrieval

- Sinhala/Tamil queries search native-language chunks when ≥100 native chunks exist, otherwise fall back to English chunks.
- English is the internal reasoning language; input is translated to English before retrieval, and the answer is translated back for non-English responses.
- Final answer generation for Sinhala/Tamil uses `qwen/qwen3-32b`; English uses `llama-3.1-8b-instant`.

### Data pipeline (`multi-religion/{religion}/`)

Each religion has:
- `data_loader.py` — fetches raw scripture from public APIs (SuttaCentral, GetBible, Quran API, etc.)
- `chunk_and_embed.py` — chunks verses, embeds with ONNX, builds SQLite + FAISS, uploads to HuggingFace (`sdevr/religious-ai-data`)

**Data files are not in Git.** They are generated locally, uploaded to HuggingFace, and downloaded at runtime by `data_fetcher.py` into `/tmp/religious-ai-data/{religion}/`.

### Frontend (`frontend/religious-chatbot/src/`)

React 18 + Vite. Key components:
- `Landingpage.jsx` — religion and language selection
- `Chatbot.jsx` — chat UI, message state, calls `POST /ask`
- `App.jsx` — root, routing between landing and chat

No global state library — uses React `useState`/`useEffect` throughout.
