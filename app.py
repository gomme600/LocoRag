#!/usr/bin/env python3
"""Documentation Chatbot — Agentic RAG Pipeline.

Entry point: initialises Flask, ChromaDB, document ingestion, and starts
the web server.  All logic lives in the companion modules:

  config_mgr   – configuration loading and constants
  ingestion    – PDF/XML extraction, chunking, ChromaDB, BM25
  llm          – local and remote LLM streaming/blocking calls
  retrieval    – hybrid BM25+vector RAG search, chunk expansion
  orchestrator – query classification, scoring, evaluation, expert builder
  routes       – Flask route handlers (chat, health, PDF/JIRA serving)
"""

import sys
import os
import time
import threading

# Force unbuffered output so Docker logs stream in real time
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import requests
from flask import Flask

from config_mgr import (
    CFG, LLAMA_SERVER_URL, LLAMA_FAST_URL, DOCS_DIR,
    LLM_MODE, LLM_PARALLEL_SLOTS, REMOTE_LLM_CFG, REMOTE_LLM_BASE,
)
from ingestion import (
    state as db_state, init_chroma, compute_docs_hash,
    ingest_documents, update_document_list, start_docs_watcher,
    ingest_progress,
)
from routes import register_routes

# Global startup state — routes check this to decide splash vs normal page
startup_state = {
    'ready': False,
    'phase': 'starting',
    'detail': '',
}

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "CHANGE-ME-set-SECRET_KEY-env-var")

# Register all routes (they check startup_state for splash)
register_routes(app, startup_state=startup_state)


def wait_for_llm(timeout=300):
    if LLM_MODE == "remote":
        print("  ℹ️  Running in remote-only mode — skipping local LLM startup check")
        if REMOTE_LLM_BASE:
            print(f"⏳ Checking remote LLM at {REMOTE_LLM_BASE}...")
            try:
                r = requests.get(f"{REMOTE_LLM_BASE}/v1/models", timeout=10)
                if r.status_code == 200:
                    print(f"🟢 Remote LLM is online!")
                else:
                    print(f"🔴 Remote LLM returned {r.status_code}")
            except Exception:
                print(f"🔴 Remote LLM not reachable — will retry on requests")
        return
    servers = [("Main (thinking)", LLAMA_SERVER_URL)]
    if LLAMA_FAST_URL != LLAMA_SERVER_URL:
        servers.append(("Fast (orchestrator)", LLAMA_FAST_URL))
    else:
        print("  ℹ️  Fast model not configured — using main model for all tasks")
    for name, url in servers:
        print(f"⏳ Waiting for {name} LLM at {url}...")
        start = time.time()
        while time.time() - start < timeout:
            try:
                r = requests.get(f"{url}/health", timeout=3)
                if r.json().get("status") == "ok":
                    print(f"🟢 {name} LLM is online!")
                    break
            except Exception:
                pass
            time.sleep(2)
        else:
            print(f"🔴 {name} LLM not available — starting anyway")


def background_init():
    """Run the slow initialization steps in background while Flask serves the splash page."""
    try:
        startup_state['phase'] = 'llm'
        startup_state['detail'] = 'Waiting for LLM servers...'
        wait_for_llm()

        startup_state['phase'] = 'chroma'
        startup_state['detail'] = 'Initializing database...'
        init_chroma()
        db_state['docs_hash'] = compute_docs_hash()

        startup_state['phase'] = 'ingesting'
        startup_state['detail'] = 'Ingesting documents...'
        print("\n📚 Ingesting documents...\n")
        ingest_documents()
        update_document_list()
        print(f"  📋 Documents: {db_state['document_list_cache']}")

        startup_state['phase'] = 'warmup'
        startup_state['detail'] = 'Warming up models...'
        print("🔥 Warming up embedding model...")
        db_state['collection'].query(query_texts=["warmup"], n_results=1)

        start_docs_watcher()
        startup_state['ready'] = True
        startup_state['phase'] = 'ready'
        startup_state['detail'] = ''
        print("✅ Ready!\n")
    except Exception as e:
        startup_state['phase'] = 'error'
        startup_state['detail'] = str(e)
        print(f"❌ Startup error: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("  🤖 Documentation Chatbot — Agentic Pipeline")
    print("=" * 60)
    r_cfg = CFG["retrieval"]
    g_cfg = CFG["generation"]
    p_cfg = CFG["pipeline"]
    print(f"  Main LLM (expert):       {LLAMA_SERVER_URL}")
    print(f"  Fast LLM (orchestrator): {LLAMA_FAST_URL}")
    print(f"  LLM mode:                {LLM_MODE}")
    if LLM_MODE in ("remote", "both"):
        rm = REMOTE_LLM_CFG
        print(f"  Remote LLM:              {REMOTE_LLM_BASE}")
        print(f"    fast_model={rm.get('fast_model')}, expert_model={rm.get('expert_model')}")
    print(f"  Retrieval: TOP_K={r_cfg['top_k']}, "
          f"BM25={r_cfg['bm25_weight']}/Vec={r_cfg['vector_weight']}")
    print(f"  Pipeline: max_rounds={p_cfg['max_search_rounds']}, "
          f"broad_k={p_cfg['broad_top_k']}, expert_k={p_cfg['expert_top_k']}")
    print(f"  Generation: expert_max_tokens={p_cfg['expert_max_tokens']}")
    print(f"  LLM parallel slots: {LLM_PARALLEL_SLOTS}")

    # Start Flask immediately, run init in background
    init_thread = threading.Thread(target=background_init, daemon=True)
    init_thread.start()

    print("🌐 Starting web server on http://0.0.0.0:5000 (init in background)\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
