"""RAG retrieval module for the documentation chatbot.

Provides hybrid BM25 + vector retrieval with neighbour-chunk expansion,
JIRA issue-key direct lookup, on/off keyword boosting, HyDE hypothetical
document expansion, and cross-encoder reranking.
"""

import re
import time
import threading

from config_mgr import CFG

# ── Shared ingestion state ────────────────────────────────────────────────────
from ingestion import state as _state

def _collection():
    return _state["collection"]

def _chunk_index():
    return _state["chunk_index"]

def _chunk_texts():
    return _state["chunk_texts"]

def _chunk_metadata():
    return _state["chunk_metadata"]

def _bm25_index():
    return _state["bm25_index"]

# ── BM25 tokeniser (duplicated here to avoid circular imports) ────────────────
_BM25_TOKEN_RE = re.compile(r'[a-z0-9]+')

def bm25_tokenize(text: str) -> list[str]:
    return _BM25_TOKEN_RE.findall(text.lower())

# ── JIRA issue-key regex (built from config) ──────────────────────────────────
_issue_patterns = CFG.get("issue_key_patterns", [])
_issue_pattern_str = "|".join(re.escape(p) for p in _issue_patterns)
ISSUE_KEY_RE = re.compile(rf'\b((?:{_issue_pattern_str})-\d+)\b', re.IGNORECASE)


# ── Cross-encoder reranking (lazy-loaded) ─────────────────────────────────────

_reranker = None
_reranker_loaded = False
_reranker_lock = threading.Lock()

def _get_reranker():
    """Lazy-load cross-encoder model. Returns None if unavailable."""
    global _reranker, _reranker_loaded
    if _reranker_loaded:
        return _reranker
    with _reranker_lock:
        if _reranker_loaded:
            return _reranker
        try:
            from sentence_transformers import CrossEncoder
            model_name = CFG.get("retrieval", {}).get(
                "cross_encoder_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
            print(f"  📦 Loading cross-encoder: {model_name}")
            t0 = time.time()
            _reranker = CrossEncoder(model_name, max_length=512)
            print(f"  ✅ Cross-encoder loaded in {time.time()-t0:.1f}s")
        except Exception as e:
            print(f"  ⚠️  Cross-encoder unavailable: {e}")
            _reranker = None
        _reranker_loaded = True
    return _reranker


def cross_encoder_rerank(query: str, candidates: list[dict]) -> list[dict]:
    """Rerank candidates using a cross-encoder. Returns candidates with ce_score added."""
    reranker = _get_reranker()
    if not reranker or not candidates:
        return candidates
    pairs = [(query, c["text"][:512]) for c in candidates]
    try:
        scores = reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        for i, c in enumerate(candidates):
            c["ce_score"] = float(scores[i])
    except Exception as e:
        print(f"  ⚠️  Cross-encoder scoring failed: {e}")
        return candidates
    return candidates


# ── HyDE (Hypothetical Document Embeddings) ──────────────────────────────────

def hyde_expand(query: str) -> str:
    """Generate a hypothetical document passage to use for vector search."""
    from llm import query_remote_blocking
    messages = [
        {"role": "system", "content":
         "You are a technical documentation writer. Write a SHORT paragraph (3-5 sentences) "
         "that would appear in a technical specification document answering this question. "
         "Use specific technical terms, parameter names, D-Bus paths, file paths, and commands. "
         "Do NOT say you don't know. Just write the paragraph as if it exists in the documentation."},
        {"role": "user", "content": query}
    ]
    try:
        hypo = query_remote_blocking(messages, max_tokens=CFG["retrieval"].get("hyde_max_tokens", 200), use_fast=True)
        if hypo and len(hypo) > 20:
            return hypo
    except Exception as e:
        print(f"  ⚠️  HyDE generation failed: {e}")
    return query


# ── Public API ────────────────────────────────────────────────────────────────

def issue_key_retrieve(query: str, top_k: int) -> list[dict]:
    """If the query contains JIRA issue keys, retrieve their chunks directly."""
    keys = ISSUE_KEY_RE.findall(query)
    if not keys:
        return []

    collection = _collection()
    results = []
    seen = set()
    for key in keys:
        key_upper = key.upper()
        try:
            matched = collection.get(
                where_document={"$contains": f"[{key_upper}]"},
                include=["documents", "metadatas", "embeddings"])
            for i, cid in enumerate(matched["ids"]):
                if cid in seen:
                    continue
                seen.add(cid)
                meta = matched["metadatas"][i]
                results.append({
                    "text": matched["documents"][i],
                    "source": meta["source"],
                    "page": meta.get("page", 0),
                    "chunk_index": meta.get("chunk_index", -1),
                    "tags": meta.get("tags", ""),
                    "distance": 0.01,
                })
        except Exception as e:
            print(f"  ⚠️  Issue key lookup error for {key_upper}: {e}")

    return results[:top_k]


def expand_chunk(source: str, page: int, idx: int) -> str:
    """Return the centre chunk together with its neighbours within the same header group."""
    chunk_index = _chunk_index()
    window = CFG["retrieval"]["neighbor_expansion_window"]
    center_id = f"{source}::p{page}::chunk_{idx}"
    center_text = chunk_index.get(center_id, "")

    center_header = ""
    header_match = re.match(r'\[([^\]]+)\]', center_text)
    if header_match:
        center_header = header_match.group(1).split()[0]

    texts = []
    for offset in range(-window, window + 1):
        if offset == 0:
            texts.append(center_text)
            continue
        neighbor_idx = idx + offset
        neighbor_id = None
        if neighbor_idx < 0:
            for try_idx in range(10, -1, -1):
                prev_id = f"{source}::p{page - 1}::chunk_{try_idx}"
                if prev_id in chunk_index:
                    neighbor_id = prev_id
                    break
        else:
            neighbor_id = f"{source}::p{page}::chunk_{neighbor_idx}"
            if neighbor_id not in chunk_index and offset > 0:
                neighbor_id = f"{source}::p{page + 1}::chunk_0"

        if not neighbor_id or neighbor_id not in chunk_index:
            continue

        neighbor_text = chunk_index[neighbor_id]
        if center_header:
            neighbor_header_match = re.match(r'\[([^\]]+)\]', neighbor_text)
            if neighbor_header_match:
                neighbor_header = neighbor_header_match.group(1).split()[0]
                if neighbor_header != center_header:
                    continue
        texts.append(neighbor_text)

    return "\n\n".join(texts) if texts else center_text


def deep_expand_chunk(source: str, page: int, max_tokens: int = 2000) -> str:
    """Get ALL chunks from the same source+page (full JIRA issue / full PDF page).

    For JIRA: collects every chunk with matching source+page (the entire issue).
    For PDFs: collects all chunks from that page, respecting a token budget.
    """
    chunk_index = _chunk_index()
    texts = []
    total_len = 0
    for ci in range(50):  # max 50 chunks per page
        cid = f"{source}::p{page}::chunk_{ci}"
        if cid not in chunk_index:
            break
        text = chunk_index[cid]
        if total_len + len(text) > max_tokens * 4:  # rough char-to-token
            break
        texts.append(text)
        total_len += len(text)

    return "\n\n".join(texts) if texts else ""


def on_off_filter(query: str, candidates: list[dict]) -> list[dict]:
    """Boost or penalise candidates based on on/off keyword intent."""
    query_lower = query.lower()
    on_kws = CFG["on_off_keywords"]["on"]
    off_kws = CFG["on_off_keywords"]["off"]

    wants_on = any(kw in query_lower for kw in on_kws)
    wants_off = any(kw in query_lower for kw in off_kws)

    if not wants_on and not wants_off:
        return candidates

    for c in candidates:
        text_lower = c["text"].lower()
        if wants_on:
            if "turn on" in text_lower or ("boolean:true" in text_lower and "turn off" not in text_lower):
                c["reranked_score"] -= 0.08
            if "turn off" in text_lower:
                c["reranked_score"] += 0.15
        elif wants_off:
            if "turn off" in text_lower or "boolean:false" in text_lower:
                c["reranked_score"] -= 0.08
            if "turn on" in text_lower and "turn off" not in text_lower:
                c["reranked_score"] += 0.15

    candidates.sort(key=lambda x: x["reranked_score"])
    return candidates


def keyword_recall(terms: list[str], top_k: int = 30, source_filter: list[str] = None) -> list[dict]:
    """Direct keyword search in ChromaDB using where_document $contains.
    
    Finds ALL chunks containing exact terms (like D-Bus interface paths,
    specific parameter names) that semantic search might miss.
    
    Uses per-source capping to ensure diversity (no single source floods results).
    Ranks results by tag priority from config.
    """
    collection = _collection()
    
    max_per_source = CFG.get("keyword_recall", {}).get("max_per_source", 8)
    
    results = []
    seen_keys = set()
    source_counts = {}
    
    for term in terms:
        if len(term) < 4:
            continue
        try:
            where_clause = {}
            if source_filter:
                if len(source_filter) == 1:
                    where_clause = {"source": source_filter[0]}
                else:
                    where_clause = {"source": {"$in": source_filter}}
            
            hits = collection.get(
                where=where_clause if where_clause else None,
                where_document={"$contains": term},
                include=["documents", "metadatas"],
                limit=top_k * 3  # Fetch more, then cap per source
            )
            hit_count = len(hits.get("documents", []))
            for doc_text, meta in zip(hits.get("documents", []), hits.get("metadatas", [])):
                src_name = meta.get("source", "")
                pg = meta.get("page", 0)
                if source_filter and src_name not in source_filter:
                    continue
                
                # Per-source cap for diversity
                source_counts[src_name] = source_counts.get(src_name, 0)
                if source_counts[src_name] >= max_per_source:
                    continue
                
                key = (src_name, pg, doc_text[:80])
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                source_counts[src_name] += 1
                
                distance = 0.25  # Fixed distance for all keyword recall results
                
                results.append({
                    "text": doc_text,
                    "source": src_name,
                    "page": pg,
                    "chunk_index": meta.get("chunk_index", -1),
                    "tags": tags,
                    "distance": distance,
                    "_keyword_recall": True,
                })
        except Exception as e:
            print(f"  ⚠️ keyword_recall error for '{term}': {e}")
    
    results.sort(key=lambda r: (r["distance"], r["source"], r["page"]))
    return results[:top_k]


def retrieve(query: str, top_k: int = None,
             source_filter: list[str] = None,
             use_hyde: bool = True) -> list[dict]:
    """Main RAG retrieval: hybrid BM25 + vector search with HyDE + cross-encoder reranking.

    source_filter: optional list of source filenames to restrict search to.
    use_hyde: whether to use HyDE expansion and cross-encoder (default True).
              Set False for supplementary/focused retrievals to avoid LLM calls.
    """
    if top_k is None:
        top_k = CFG["retrieval"]["top_k"]

    collection = _collection()
    chunk_index = _chunk_index()
    chunk_texts = _chunk_texts()
    chunk_metadata = _chunk_metadata()
    bm25_index = _bm25_index()

    multiplier = CFG["retrieval"]["rerank_candidates_multiplier"]
    n_candidates = min(top_k * max(multiplier, 12), CFG["retrieval"].get("max_candidates_enhanced", 200))
    threshold = CFG["retrieval"]["relevance_threshold"]
    bm25_w = CFG["retrieval"]["bm25_weight"]
    vector_w = CFG["retrieval"]["vector_weight"]

    # HyDE: use a hypothetical document for vector search (skip for supplementary calls)
    vec_query = query
    if use_hyde:
        hyde_text = hyde_expand(query)
        if hyde_text != query:
            print(f"  🔮 HyDE: {hyde_text[:120]}...")
            vec_query = hyde_text

    # Build ChromaDB where clause for source filtering
    where_clause = None
    if source_filter:
        if len(source_filter) == 1:
            where_clause = {"source": source_filter[0]}
        else:
            where_clause = {"source": {"$in": source_filter}}

    vec_results = collection.query(query_texts=[vec_query], n_results=n_candidates,
                                   where=where_clause)

    # Also query with the original query to not miss exact keyword matches
    if vec_query != query:
        orig_results = collection.query(query_texts=[query], n_results=n_candidates // 2,
                                        where=where_clause)
    else:
        orig_results = None

    query_tokens = bm25_tokenize(query)
    bm25_scores = bm25_index.get_scores(query_tokens) if bm25_index else []

    bm25_max = max(bm25_scores) if len(bm25_scores) > 0 and max(bm25_scores) > 0 else 1.0

    candidate_map = {}

    # Add HyDE vector results
    for i in range(len(vec_results["ids"][0])):
        cid = vec_results["ids"][0][i]
        dist = vec_results["distances"][0][i] if vec_results.get("distances") else 1.0
        if dist > threshold:
            continue
        meta = vec_results["metadatas"][0][i]
        candidate_map[cid] = {
            "text": vec_results["documents"][0][i],
            "source": meta["source"],
            "page": meta.get("page", "?"),
            "chunk_index": meta.get("chunk_index", -1),
            "tags": meta.get("tags", ""),
            "vector_dist": dist,
            "bm25_score": 0.0,
        }

    # Merge original query results (dual-query when HyDE was used)
    if orig_results:
        for i in range(len(orig_results["ids"][0])):
            cid = orig_results["ids"][0][i]
            dist = orig_results["distances"][0][i] if orig_results.get("distances") else 1.0
            if dist > threshold:
                continue
            if cid in candidate_map:
                # Keep the better (lower) distance
                candidate_map[cid]["vector_dist"] = min(candidate_map[cid]["vector_dist"], dist)
            else:
                meta = orig_results["metadatas"][0][i]
                candidate_map[cid] = {
                    "text": orig_results["documents"][0][i],
                    "source": meta["source"],
                    "page": meta.get("page", "?"),
                    "chunk_index": meta.get("chunk_index", -1),
                    "tags": meta.get("tags", ""),
                    "vector_dist": dist,
                    "bm25_score": 0.0,
                }

    for idx, score in enumerate(bm25_scores):
        if score <= 0 or idx >= len(chunk_metadata):
            continue
        normalized_bm25 = score / bm25_max
        meta = chunk_metadata[idx]
        if source_filter and meta["source"] not in source_filter:
            continue
        cid = meta["id"]
        if cid in candidate_map:
            candidate_map[cid]["bm25_score"] = normalized_bm25
        elif normalized_bm25 > 0.3:
            candidate_map[cid] = {
                "text": chunk_texts[idx],
                "source": meta["source"],
                "page": meta.get("page", "?"),
                "chunk_index": meta.get("chunk_index", -1),
                "tags": meta.get("tags", ""),
                "vector_dist": 0.6,
                "bm25_score": normalized_bm25,
            }

    candidates = []
    test_doc_boost = CFG["retrieval"].get("test_doc_boost", 0.0)
    term_boost = CFG["retrieval"].get("query_term_boost", 0.02)
    stop = {"what", "that", "this", "with", "from", "have", "will", "been", "does",
            "how", "the", "and", "for", "are", "but", "not", "you", "all", "can",
            "her", "was", "one", "our", "out", "into", "about", "which", "when",
            "make", "like", "just", "over", "such", "also", "some", "could", "them",
            "than", "then", "each", "would", "there", "their", "said", "using"}
    key_terms = [w for w in re.findall(r'[a-z0-9]+', query.lower())
                 if len(w) >= 3 and w not in stop]
    for cid, c in candidate_map.items():
        bm25_dist = 1.0 - c["bm25_score"]
        fused = vector_w * c["vector_dist"] + bm25_w * bm25_dist
        src_lower = c["source"].lower()
        if test_doc_boost > 0 and ("test" in src_lower or "result" in src_lower):
            fused -= test_doc_boost
        if term_boost > 0 and key_terms:
            text_lower = c["text"].lower()
            for term in key_terms:
                if term in text_lower:
                    fused -= term_boost
        c["reranked_score"] = fused
        c["distance"] = c["vector_dist"]
        candidates.append(c)

    candidates = on_off_filter(query, candidates)

    # Cross-encoder reranking (skip for supplementary calls without HyDE)
    # Only rerank the top candidates (cap at 80) for speed — the best ones from
    # BM25+vector are already near the top, cross-encoder just reorders them.
    CE_MAX_CANDIDATES = CFG["retrieval"].get("cross_encoder_max_candidates", 80)
    if use_hyde and candidates:
        # Sort by initial fusion score first, then only score the best ones
        candidates.sort(key=lambda x: x["reranked_score"])
        ce_candidates = candidates[:CE_MAX_CANDIDATES]
        remaining = candidates[CE_MAX_CANDIDATES:]
        ce_candidates = cross_encoder_rerank(query, ce_candidates)
        if ce_candidates and "ce_score" in ce_candidates[0]:
            ce_scores = [c.get("ce_score", 0) for c in ce_candidates]
            ce_min = min(ce_scores)
            ce_max = max(ce_scores)
            ce_range = ce_max - ce_min if ce_max != ce_min else 1.0
            ce_weight = CFG["retrieval"].get("cross_encoder_weight", 0.6)
            fusion_weight = 1.0 - ce_weight
            for c in ce_candidates:
                ce_norm = (c.get("ce_score", 0) - ce_min) / ce_range
                c["reranked_score"] = fusion_weight * c["reranked_score"] + ce_weight * (1.0 - ce_norm)
            ce_candidates.sort(key=lambda x: x["reranked_score"])
            print(f"  🎯 Cross-encoder reranked {len(ce_candidates)} candidates")
        candidates = ce_candidates + remaining

    docs = []
    seen_chunks = set()
    expand_count = CFG["retrieval"].get("neighbor_expansion_count", 1)
    expanded = 0
    for c in candidates:
        if len(docs) >= top_k:
            break
        source = c["source"]
        page = c["page"]
        chunk_idx = c["chunk_index"]
        chunk_key = (source, page, chunk_idx)
        if chunk_key in seen_chunks:
            continue
        seen_chunks.add(chunk_key)

        if expanded < expand_count and chunk_idx >= 0 and chunk_index:
            text = expand_chunk(source, page, chunk_idx)
            expanded += 1
        else:
            text = c["text"]

        docs.append({
            "text": text,
            "source": source,
            "page": page,
            "chunk_index": chunk_idx,
            "tags": c.get("tags", ""),
            "distance": round(c["distance"], 4),
        })

    # Keyword fallback – if key query terms are missing from results,
    # swap the last result for a candidate that contains them.
    if key_terms and docs:
        all_text = " ".join(d["text"].lower() for d in docs)
        missing_terms = [t for t in key_terms if t not in all_text]
        if missing_terms:
            for c in candidates:
                c_key = (c["source"], c["page"], c["chunk_index"])
                text_lower = c["text"].lower()
                if all(mt in text_lower for mt in missing_terms):
                    if c_key not in seen_chunks:
                        swap_text = c["text"]
                        if chunk_index:
                            swap_text = expand_chunk(c["source"], c["page"], c["chunk_index"])
                        docs[-1] = {
                            "text": swap_text,
                            "source": c["source"],
                            "page": c["page"],
                            "chunk_index": c["chunk_index"],
                            "tags": c.get("tags", ""),
                            "distance": round(c["distance"], 4),
                        }
                        break
    return docs
