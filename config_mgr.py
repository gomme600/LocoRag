"""Configuration management for the documentation chatbot.

Loads settings from a JSON config file (path controlled by the CONFIG_PATH env
var), merges them over sensible defaults, and exposes every config-derived
constant that the rest of the application needs.
"""

import os
import json

# ── Configuration ──────────────────────────────────────────────────────────────

CONFIG_PATH = os.environ.get("CONFIG_PATH", "/app/config.json")


def load_config() -> dict:
    """Load config from JSON file, falling back to defaults."""
    defaults = {
        "llm": {"server_url": "http://llm:8080", "temperature": 0,
                "frequency_penalty": 0.5, "presence_penalty": 0.3,
                "queue_timeout_seconds": 300},
        "llm_mode": "local",
        "remote_llm": {"base_url": "", "api_key": "dummy",
                        "fast_model": "gpt-4o-mini", "expert_model": "gpt-4o-mini",
                        "temperature": 0.3, "max_tokens_fast": 2000,
                        "max_tokens_expert": 4000},
        "retrieval": {"chunk_size": 800, "chunk_overlap": 200,
                      "top_k": 7,
                      "relevance_threshold": 0.65, "bm25_weight": 0.4,
                      "vector_weight": 0.6, "rerank_candidates_multiplier": 4,
                      "neighbor_expansion_window": 1, "max_query_length": 500},
        "generation": {"max_tokens": 2400,
                       "max_history_turns": 6, "max_context_tokens": 4000},
        "pipeline": {"max_search_rounds": 3, "orchestrator_max_tokens": 1200,
                     "search_query_max_tokens": 200, "broad_top_k": 15,
                     "expert_top_k": 7, "expert_max_tokens": 2400},
        "docs": {"dir": "/docs", "check_interval_seconds": 60},
        "prompts": {},
        "on_off_keywords": {
            "on": ["turn on", "enable", "power on", "start", "activate"],
            "off": ["turn off", "disable", "power off", "stop", "deactivate"]
        }
    }
    try:
        with open(CONFIG_PATH) as f:
            user_cfg = json.load(f)
        for section in defaults:
            if section in user_cfg and isinstance(defaults[section], dict):
                defaults[section].update(user_cfg[section])
            elif section in user_cfg:
                defaults[section] = user_cfg[section]
        # Also pick up any extra keys from user config not in defaults
        for section in user_cfg:
            if section not in defaults:
                defaults[section] = user_cfg[section]
        print(f"  📋 Loaded config from {CONFIG_PATH}")
    except FileNotFoundError:
        print(f"  ⚠️  Config not found at {CONFIG_PATH}, using defaults")
    except json.JSONDecodeError as e:
        print(f"  ⚠️  Invalid config JSON: {e}, using defaults")
    return defaults


CFG = load_config()

LLAMA_SERVER_URL = os.environ.get("LLAMA_SERVER_URL", CFG["llm"]["server_url"])
LLAMA_FAST_URL = os.environ.get("LLAMA_FAST_URL", LLAMA_SERVER_URL)
DOCS_DIR = os.environ.get("DOCS_DIR", CFG["docs"]["dir"])
CHROMA_DIR = os.environ.get("CHROMA_DIR", "/data/chroma")
COLLECTION_NAME = "product_docs"
LLM_PARALLEL_SLOTS = int(os.environ.get("LLM_PARALLEL_SLOTS", "1"))

# Remote LLM config
LLM_MODE = CFG.get("llm_mode", "local")  # "local", "remote", "both"
REMOTE_LLM_CFG = CFG.get("remote_llm", {})
REMOTE_LLM_BASE = REMOTE_LLM_CFG.get("base_url", "").rstrip("/")
REMOTE_LLM_KEY = REMOTE_LLM_CFG.get("api_key", "dummy")

SUPPORTED_EXTENSIONS = (
    '.pdf', '.xml',
    '.docx', '.doc',
    '.xlsx', '.xls',
    '.pptx', '.ppt',
    '.csv', '.tsv',
    '.txt', '.log', '.md', '.rst',
    '.html', '.htm',
    '.json',
    '.png', '.jpg', '.jpeg', '.tiff', '.bmp', '.gif',
)
