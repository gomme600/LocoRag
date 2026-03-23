# 🚂 LocoRag

**Local. Crazy fast. RAG.**

An open-source AI document assistant that runs on tiny hardware. Drop in your PDFs, JIRA exports, Word docs, spreadsheets, or images — LocoRag indexes them and answers questions with cited, grounded responses through an agentic retrieval pipeline.

Tested on an **Intel i3 dual-core with 8GB RAM** using [Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF). Also connects to remote APIs or your **GitHub Copilot subscription** with one click.

![License](https://img.shields.io/badge/license-MIT-blue.svg)

---

## One-Click Start

```bash
git clone https://github.com/YOUR_USERNAME/locorag.git
cd locorag
./setup.sh
```

This downloads a small Qwen3.5-0.8B model (~533 MB), creates a config, and starts everything. Add your documents to `docs/` and open **http://localhost:5000**.

---

## Four Ways to Run

| Mode | Description | Setup |
|------|-------------|-------|
| 🖥️ **Local** | Two llama.cpp instances with GGUF models — fully offline | `./setup.sh` or `docker compose --profile local up` |
| ☁️ **Remote (server)** | Admin-configured OpenAI/Anthropic/compatible API for all users | Set `remote_llm` in `config.json` |
| 🔑 **Remote (per-user)** | Each user enters their own API URL + key in the settings panel | Users configure in ⚙️ Settings |
| 🐙 **Copilot (per-user)** | One-click GitHub Copilot OAuth — no API key needed | Users click 🐙 Connect in ⚙️ Settings |

Modes can be combined. Set `llm_mode` in `config.json`:
- `"local"` — Local llama.cpp only
- `"remote"` — Server-configured remote API only
- `"both"` — Local by default, users can toggle to server remote

Per-user remote and Copilot are always available regardless of mode — users configure them in the settings panel.

## Features

- **Agentic RAG pipeline** — Multi-round retrieval: orchestrator generates diverse queries, evaluates results, requests more if needed, then escalates to the expert model
- **Dual-model architecture** — Fast model (0.5–3B) for routing/orchestration, expert model (0.8–14B) for answers
- **30+ file formats** — PDF, DOCX, XLSX, PPTX, CSV, HTML, Markdown, XML, plain text, images (OCR)
- **Modular XML parsing** — Auto-detects JIRA RSS exports vs generic XML structures
- **Hybrid search** — Vector embeddings (ChromaDB) + BM25 keyword search
- **HyDE + Cross-encoder reranking** — Hypothetical Document Embedding for better vector search
- **Document viewer sidebar** — Opens cited PDFs at the exact page, JIRA tickets inline
- **Smart document detection** — Ask "show me the installation guide" and it opens the doc directly
- **Keyword recall** — Extracts CamelCase terms, D-Bus paths, and identifiers to find related content that vector search misses
- **Streaming responses** — Server-Sent Events with live thinking/reasoning display
- **GitHub Copilot integration** — One-click OAuth device flow, no API key needed
- **Multi-user** — Per-user document uploads, chat history, and LLM preferences
- **Zero-downtime ingestion** — Shadow copy-and-swap; embedding cache persists across restarts
- **Fully configurable** — Branding, prompts, retrieval parameters via `config.json`
- **Security hardened** — Path traversal protection, XSS escaping, SSRF validation

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐
│   Browser    │────▶│   LocoRag    │────▶│  llama.cpp   │
│  (SPA)       │◀────│   (Flask)    │     │  (Expert)    │
└─────────────┘ SSE └──────┬───────┘     └──────────────┘
                           │              ┌──────────────┐
                           ├─────────────▶│  llama.cpp   │
                           │              │  (Fast)      │
                           │              └──────────────┘
                           │              ┌──────────────┐
                           └─────────────▶│   ChromaDB   │
                                          │  (Vectors)   │
                                          └──────────────┘
```

**Query flow:**
1. **Classify** — Fast model classifies the query (greeting, technical, document request, etc.)
2. **Route** — Answer directly, open a document, or search
3. **Search** — Orchestrator generates diverse queries → hybrid retrieval → keyword recall
4. **Evaluate** — Reviews chunks, requests more or escalates (up to 4 rounds)
5. **Answer** — Expert model generates a cited answer from curated context
6. **Stream** — Response streamed via SSE with source links and document viewer

## Setup Options

### Option A: Quick Start (local, one command)

```bash
./setup.sh
```

Downloads Qwen3.5-0.8B Q4_K_M (~533 MB), sets up `.env`, and starts everything. Works on minimal hardware (2 cores, 8GB RAM).

For better answer quality, use a larger expert model:

```bash
# Download a 2B expert model (recommended)
curl -L -o models/expert.gguf \
  https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf

# Edit .env: EXPERT_MODEL=expert.gguf
docker compose --profile local up -d
```

### Option B: Remote API (server-wide)

```bash
cp .env.example .env
# Edit .env:
#   LLM_MODE=remote
#   REMOTE_LLM_URL=https://api.openai.com/v1
#   REMOTE_LLM_API_KEY=sk-...

docker compose up chatbot -d
```

Or set `remote_llm` in `config.json` for more control (model names, temperature, token limits).

### Option C: GitHub Copilot (per-user, no server config)

```bash
cp .env.example .env
mkdir -p docs && cp /path/to/documents/* docs/
docker compose up chatbot -d
```

Open http://localhost:5000, click ⚙️ Settings → **🐙 Connect via GitHub Copilot**. Authenticate with your GitHub account — done.

### Option D: Mixed mode

Set `LLM_MODE=both` to run local llama.cpp as default, with users able to switch to remote/Copilot per-session via the settings panel.

## Configuration

All settings live in `config.json`:

### Branding
```json
{
  "branding": {
    "app_name": "LocoRag",
    "welcome_title": "👋 Welcome to LocoRag",
    "welcome_text": "Ask me anything about your documents."
  }
}
```

### Retrieval Tuning
```json
{
  "retrieval": {
    "chunk_size": 800,
    "chunk_overlap": 100,
    "top_k": 7,
    "bm25_weight": 0.3,
    "vector_weight": 0.7,
    "cross_encoder": { "enabled": true },
    "hyde": { "enabled": true }
  }
}
```

### Issue Tracker Integration
```json
{
  "issue_key_patterns": ["PROJ", "BUG"],
  "jira": { "base_url": "https://your-jira.com" }
}
```

### Prompts
All LLM prompts (router, orchestrator, evaluator, expert) are configurable under the `prompts` key.

## Supported File Formats

| Format | Extensions | Notes |
|--------|-----------|-------|
| PDF | `.pdf` | Page-level chunking |
| Word | `.docx`, `.doc` | Paragraph extraction |
| Excel | `.xlsx`, `.xls` | Row-level per sheet |
| PowerPoint | `.pptx`, `.ppt` | Slide-level |
| CSV/TSV | `.csv`, `.tsv` | Row-level |
| HTML | `.html`, `.htm` | BeautifulSoup extraction |
| Markdown | `.md`, `.rst` | Direct chunking |
| Plain text | `.txt`, `.log` | Direct chunking |
| XML | `.xml` | Auto-detects JIRA RSS vs generic XML |
| JSON | `.json` | Key-value extraction |
| Images | `.png`, `.jpg`, `.tiff`, `.bmp` | OCR via Tesseract |

## Recommended Models

| Role | Minimum (8GB RAM) | Recommended (16GB+) |
|------|-------------------|---------------------|
| Expert | [Qwen3.5-0.8B-Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) (533 MB) | [Qwen3.5-2B-Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) (~1.5 GB) |
| Fast | [Qwen3.5-0.8B-Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF) (533 MB) | Same 0.8B is fine for orchestration |

Both models are used for different tasks: the **fast** model handles query classification, routing, and search orchestration (speed matters most). The **expert** model generates the final answer (quality matters most).

## Project Structure

```
locorag/
├── app.py              # Entry point — Flask init, startup
├── config.json         # All configuration
├── config_mgr.py       # Config loader with env var overrides
├── ingestion.py        # Document parsing, chunking, ChromaDB, BM25
├── llm.py              # LLM abstraction (llama.cpp + OpenAI API + Copilot)
├── orchestrator.py     # Agentic pipeline (classify, route, search, evaluate)
├── retrieval.py        # Hybrid search (vector + BM25 + cross-encoder + HyDE)
├── routes.py           # Flask routes, chat pipeline, Copilot OAuth
├── templates/
│   ├── index.html      # Single-page frontend (vanilla JS, no build step)
│   └── splash.html     # Loading screen
├── setup.sh            # One-click setup script
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── LICENSE
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/chat` | POST | Chat (SSE stream) |
| `/api/health` | GET | Health + index status |
| `/api/documents` | GET | List indexed documents |
| `/api/pdf/<file>` | GET | Serve PDF |
| `/api/jira/<key>` | GET | Fetch issue from indexed data |
| `/api/user/upload` | POST | Upload personal document |
| `/api/copilot/device-code` | POST | Start Copilot OAuth flow |
| `/api/copilot/poll-token` | POST | Poll for Copilot token |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_MODE` | `local` | `local`, `remote`, or `both` |
| `DOCS_DIR` | `/docs` | Path to document directory |
| `MODEL_DIR` | `./models` | Path to GGUF model files |
| `EXPERT_MODEL` | `model.gguf` | Expert model filename |
| `FAST_MODEL` | `model-fast.gguf` | Fast model filename |
| `CONCURRENT_SLOTS` | `2` | Max parallel chat requests |
| `APP_PORT` | `5000` | Web server port |

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- GitHub Copilot integration inspired by [copilot-api](https://github.com/ericc-ch/copilot-api) by ericc-ch
- LLM inference powered by [llama.cpp](https://github.com/ggml-org/llama.cpp)
- Vector search by [ChromaDB](https://github.com/chroma-core/chroma)

## Contributing

Contributions welcome! Please open an issue to discuss significant changes before submitting a PR.
