"""Flask route handlers for the documentation chatbot.

Contains the main /api/chat SSE endpoint (agentic RAG pipeline) and all
supporting API routes (health, PDF serving, JIRA tickets, config, etc.).
"""

import os
import re
import json
import time as _time
import uuid
import hashlib
import shutil
import threading

from flask import render_template, request, jsonify, Response, send_from_directory
from werkzeug.utils import secure_filename
import requests

from config_mgr import (
    CFG, LLAMA_SERVER_URL, LLAMA_FAST_URL, DOCS_DIR,
    COLLECTION_NAME, LLM_PARALLEL_SLOTS, LLM_MODE,
    REMOTE_LLM_BASE, SUPPORTED_EXTENSIONS,
)
from ingestion import (
    state as db_state, ingest_documents, init_chroma, ingest_progress,
    _extract_file, smart_chunk, jira_chunk, auto_tag_document,
    build_bm25_index, _rebuild_bm25_from_collection,
)
from llm import (
    _llm_route, query_llm_stream, query_llm_blocking, estimate_tokens,
)
from retrieval import (
    retrieve, deep_expand_chunk, expand_chunk, issue_key_retrieve, ISSUE_KEY_RE,
    keyword_recall,
)
from orchestrator import (
    classify_and_translate, normalize_query, extract_technical_terms,
    multi_query_retrieve, orchestrator_decide, orchestrator_score,
    orchestrator_evaluate, build_expert_messages, parse_orchestrator_response,
    _strip_markers, router_decide, orchestrator_target_documents,
)


def _safe_user_id(uid: str) -> str:
    """Sanitize user_id to prevent path traversal."""
    if not uid or not re.match(r'^[a-zA-Z0-9_-]{1,64}$', uid):
        return ''
    return uid


def _is_jira_source(filename: str) -> bool:
    """Check if a file is a JIRA export based on its detected content type."""
    return db_state.get('doc_content_types', {}).get(filename) == 'jira'

# ── Concurrency control ───────────────────────────────────────────────────────
local_semaphore = threading.Semaphore(LLM_PARALLEL_SLOTS)
remote_semaphore = threading.Semaphore(LLM_PARALLEL_SLOTS)
queue_lock = threading.Lock()
active_requests_local = 0
active_requests_remote = 0
queued_requests_local = 0
queued_requests_remote = 0


def register_routes(app, startup_state=None):
    """Register all Flask routes on the given app instance."""

    if startup_state is None:
        startup_state = {'ready': True, 'phase': 'ready', 'detail': ''}

    def _pipe_cfg(is_remote=False):
        """Get pipeline config merged from shared + mode-specific settings."""
        base = dict(CFG["pipeline"])
        mode_cfg = CFG.get("pipeline_remote" if is_remote else "pipeline_local", {})
        base.update(mode_cfg)
        return base

    @app.route("/")
    def index():
        if not startup_state.get('ready', False):
            return render_template("splash.html")
        return render_template("index.html")

    @app.route("/api/startup-status")
    def startup_status():
        progress = ingest_progress
        return jsonify({
            "ready": startup_state.get('ready', False),
            "phase": startup_state.get('phase', 'unknown'),
            "detail": startup_state.get('detail', ''),
            "ingestion": {
                "active": progress.get('active', False),
                "files_total": progress.get('files_total', 0),
                "files_done": progress.get('files_done', 0),
                "chunks_processed": progress.get('chunks_processed', 0),
                "current_file": progress.get('current_file', ''),
                "phase": progress.get('phase', ''),
            }
        })

    def _query_user_collection(user_id, queries, top_k=10):
        """Query a user's private ChromaDB collection and return chunks in standard format."""
        if not user_id:
            return []
        client = db_state.get('chroma_client')
        if not client:
            return []
        safe_col_name = "user_" + re.sub(r'[^a-zA-Z0-9_]', '_', user_id)[:48]
        try:
            user_col = client.get_collection(name=safe_col_name)
        except Exception:
            return []  # No collection yet
        if user_col.count() == 0:
            return []

        results = {}
        n = min(top_k, user_col.count())
        for q in queries:
            try:
                qr = user_col.query(query_texts=[q], n_results=n)
                for i in range(len(qr["ids"][0])):
                    cid = qr["ids"][0][i]
                    dist = qr["distances"][0][i] if qr.get("distances") else 1.0
                    meta = qr["metadatas"][0][i]
                    key = (meta["source"], meta.get("page", 0), qr["documents"][0][i][:80])
                    if key not in results or dist < results[key]["distance"]:
                        results[key] = {
                            "text": qr["documents"][0][i],
                            "source": meta["source"],
                            "page": meta.get("page", "?"),
                            "chunk_index": meta.get("chunk_index", -1),
                            "tags": meta.get("tags", ""),
                            "distance": dist,
                            "user_upload": True,
                        }
            except Exception:
                pass
        return sorted(results.values(), key=lambda d: d["distance"])[:top_k]

    def _expand_user_chunk(user_id, source, page, max_tokens=800):
        """Expand a user-uploaded chunk by fetching all chunks from same source+page."""
        client = db_state.get('chroma_client')
        if not client:
            return ""
        safe_col_name = "user_" + re.sub(r'[^a-zA-Z0-9_]', '_', user_id)[:48]
        try:
            user_col = client.get_collection(name=safe_col_name)
        except Exception:
            return ""
        try:
            results = user_col.get(
                where={"source": source},
                include=["documents", "metadatas"])
            texts = []
            total_len = 0
            # Gather chunks from the same page, sorted by chunk_index
            page_chunks = []
            for i, meta in enumerate(results["metadatas"]):
                if meta.get("page") == page:
                    page_chunks.append((meta.get("chunk_index", 0), results["documents"][i]))
            page_chunks.sort(key=lambda x: x[0])
            for _, text in page_chunks:
                if total_len + len(text) > max_tokens * 4:
                    break
                texts.append(text)
                total_len += len(text)
            return "\n\n".join(texts) if texts else ""
        except Exception:
            return ""

    @app.route("/api/chat", methods=["POST"])
    def chat():
        global active_requests_local, active_requests_remote
        global queued_requests_local, queued_requests_remote
        data = request.json
        query = data.get("message", "").strip()
        history = data.get("history", [])
        req_use_remote = data.get("use_remote", False)
        personal_remote_url = data.get("personal_remote_url", "").strip()
        personal_remote_key = data.get("personal_remote_key", "").strip()
        copilot_token = data.get("copilot_token", "").strip()
        copilot_model = data.get("copilot_model", "").strip()

        if personal_remote_url:
            from urllib.parse import urlparse
            parsed = urlparse(personal_remote_url)
            if parsed.scheme not in ('http', 'https'):
                personal_remote_url = ''
            elif parsed.hostname:
                import ipaddress
                try:
                    ip = ipaddress.ip_address(parsed.hostname)
                    if ip.is_private or ip.is_loopback or ip.is_link_local:
                        personal_remote_url = ''
                except ValueError:
                    pass
        excluded_docs = data.get("excluded_docs", [])
        chunk_count = data.get("chunk_count", data.get("chunk_threshold", "")).strip()
        previous_chunks = data.get("previous_chunks", [])  # [{source, page}, ...] from prior turn
        chat_user_id = request.cookies.get("chatbot_user_id", "")
        use_remote = False
        if LLM_MODE == "remote":
            use_remote = True
        elif LLM_MODE == "both" and req_use_remote:
            use_remote = True
        # Copilot token → treat as personal remote via Copilot API
        if copilot_token and not personal_remote_url:
            personal_remote_url = "https://api.githubcopilot.com"
            personal_remote_key = copilot_token
            if not copilot_model:
                copilot_model = "gpt-4o-mini"
        # Personal remote bypasses queue (own server)
        is_personal_remote = bool(personal_remote_url)

        max_query_len = CFG["retrieval"]["max_query_length"]
        if not query:
            return jsonify({"error": "Empty message"}), 400
        if len(query) > max_query_len:
            query = query[:max_query_len]

        pipe_cfg = _pipe_cfg(use_remote or is_personal_remote)

        def sse(event_type, **kwargs):
            payload = {"type": event_type}
            payload.update(kwargs)
            return f"data: {json.dumps(payload)}\n\n"

        def generate():
            global active_requests_local, active_requests_remote
            global queued_requests_local, queued_requests_remote
            cancel = threading.Event()

            _llm_route.use_remote = use_remote or is_personal_remote
            _is_remote = use_remote or is_personal_remote

            # Personal remote: override LLM endpoint for this request
            if is_personal_remote:
                _llm_route.personal_remote = {
                    "base_url": personal_remote_url,
                    "api_key": personal_remote_key or "dummy",
                    "model": copilot_model or "",
                }
            else:
                _llm_route.personal_remote = None

            sem = remote_semaphore if _is_remote else local_semaphore

            if is_personal_remote:
                yield sse("status", message="🔗 Using your personal remote LLM...")
            elif _is_remote:
                yield sse("status", message="🌐 Using remote LLM...")

            # ── Acquire the appropriate semaphore (personal remote bypasses) ──
            if is_personal_remote:
                # No queue for personal remote — user has own capacity
                yield sse("queue_done")
            else:
                need_to_wait = False
                with queue_lock:
                    need_to_wait = sem._value == 0
                    if need_to_wait:
                        if _is_remote:
                            queued_requests_remote += 1
                        else:
                            queued_requests_local += 1

                if need_to_wait:
                    active = active_requests_remote if _is_remote else active_requests_local
                    queued = queued_requests_remote if _is_remote else queued_requests_local
                    yield sse("queue", position=active + queued - LLM_PARALLEL_SLOTS,
                              active=active)

                acquired = sem.acquire(timeout=CFG["llm"]["queue_timeout_seconds"])

            try:
                if not is_personal_remote:
                    with queue_lock:
                        if need_to_wait:
                            if _is_remote:
                                queued_requests_remote -= 1
                            else:
                                queued_requests_local -= 1
                        if not acquired:
                            yield sse("content", content="⏳ Server busy. Please try again shortly.")
                            yield sse("done")
                            return
                        if _is_remote:
                            active_requests_remote += 1
                        else:
                            active_requests_local += 1

                    yield sse("queue_done")
                _t0 = _time.time()
                _timings = {}
                yield sse("status", message="🤖 Analyzing your question...")

                # ── Step 1: Classify query + detect language ──────────
                _tc = _time.time()
                prev_chunk_sources = [pc.get("source", "") for pc in previous_chunks if pc.get("source")]
                classification = classify_and_translate(query, history,
                                                        previous_chunk_sources=prev_chunk_sources)
                _timings['classify'] = _time.time() - _tc
                en_query = classification['english_query']
                query_type = classification['query_type']
                extra_kws = classification.get('extra_keywords', [])
                lang = classification.get('language', 'english')

                classify_info = (
                    f"🔍 Query classification:\n"
                    f"  Language: {lang}\n"
                    f"  English: {en_query}\n"
                    f"  Type: {query_type}\n"
                    f"  Extra keywords: {extra_kws}\n"
                )
                yield sse("thinking", content=classify_info)
                print(f"  🏷️  Classify: {query_type} lang={lang} kw={extra_kws}")

                # ── Step 2: Router decides — answer directly or search docs ──
                _tr0 = _time.time()
                router_result = router_decide(query, history, classification)
                _timings['router'] = _time.time() - _tr0
                router_decision = router_result['decision']

                yield sse("thinking", content=f"🤖 Router decision: {router_decision}\n")
                print(f"  🚦 Router: {router_decision}")

                if router_decision == 'answer':
                    # Router answered directly (greeting, conversational, etc.)
                    yield sse("intent", intent="chat")
                    yield sse("content", content=router_result['response'])
                    yield sse("done")
                    return

                if router_decision == 'document':
                    # Router matched a specific document — open it in the sidebar
                    matched_doc = router_result.get('matched_doc', '')
                    matched_name = router_result.get('matched_name', '')
                    yield sse("intent", intent="document")
                    yield sse("content",
                              content=f"Here's the **{matched_name}** document.")

                    ext = os.path.splitext(matched_doc)[1].lower()
                    from urllib.parse import quote as _url_quote
                    encoded = _url_quote(matched_doc, safe='')
                    label = matched_name[:35] if len(matched_name) <= 35 else matched_name[:33] + '…'

                    if ext == '.pdf':
                        refs = [{"type": "pdf", "file": matched_doc,
                                 "url": f"api/pdf/{encoded}",
                                 "label": label, "pages": [1],
                                 "user_upload": False}]
                    elif _is_jira_source(matched_doc):
                        # JIRA issue databases can't be displayed as-is
                        yield sse("content",
                                  content=f"\n\nThis is a JIRA issues database. "
                                  f"Ask me a question about its contents and I'll search it for you.")
                        refs = []
                    else:
                        refs = [{"type": "text", "file": matched_doc,
                                 "url": f"api/pdf/{encoded}",
                                 "label": label, "user_upload": False}]

                    if refs:
                        yield sse("viewer_refs", refs=refs)
                    yield sse("done")
                    return

                # ── Step 3: Build search queries (router said [SEARCH]) ──
                normalized = normalize_query(en_query)
                search_queries = [normalized]
                if normalized != en_query:
                    search_queries.append(en_query)
                if query != en_query and query not in search_queries:
                    search_queries.append(query)
                issue_keys = ISSUE_KEY_RE.findall(normalized)
                for key in issue_keys:
                    search_queries.append(key.upper())
                # Skip generic words from tech terms too  
                skip_terms = {'Include', 'Describe', 'List', 'Walk', 'Every',
                              'Each', 'Step', 'What', 'From', 'Access', 'First'}
                tech_terms = extract_technical_terms(normalized)
                for t in tech_terms:
                    if t not in search_queries and t not in skip_terms:
                        search_queries.append(t)
                skip_kws = {'bug', 'defect', 'ticket', 'hello', 'welcome',
                            'introduction', 'resolved', 'setup', 'include',
                            'describe', 'explain', 'walk', 'through', 'every',
                            'step', 'all', 'what', 'how', 'the', 'and', 'from',
                            'list', 'each', 'access', 'first', 'available'}
                for kw in extra_kws:
                    if kw.lower() not in skip_kws and kw.lower() not in [q.lower() for q in search_queries]:
                        search_queries.append(kw)
                    if ' ' in kw:
                        for word in kw.split():
                            w = word.strip().lower()
                            if len(w) >= 4 and w not in skip_kws and w not in [q.lower() for q in search_queries]:
                                search_queries.append(word.strip())

                # Filter out very short generic words that hurt BM25
                # Keep: 4+ chars, ALL-CAPS acronyms (APN, SIM), terms with hyphens/digits
                search_queries = [q for q in search_queries
                                  if len(q) >= 4 or (q.upper() == q and q.isalpha()) or '-' in q or any(c.isdigit() for c in q)]

                action, content, meta = 'search', '', {'queries': search_queries}
                raw_response = f"({query_type} query)"
                print(f"  💬 Query: {query!r}  →  search with: {search_queries}")

                yield sse("thinking", content=f"🤖 Orchestrator analysis:\n{raw_response}\n→ Decision: {action}\n")

                # ── Document search flow ──────────────────────────────
                yield sse("intent", intent="document")

                search_queries = meta.get('queries', [query])
                if not search_queries:
                    search_queries = [query]

                all_chunks = {}
                all_queries = list(search_queries)
                final_chunks = []
                broad_top_k = pipe_cfg["broad_top_k"]
                # User chunk count override from settings
                if chunk_count:
                    try:
                        user_k = int(chunk_count)
                        if 1 <= user_k <= 500:
                            broad_top_k = user_k
                    except ValueError:
                        pass
                max_rounds = pipe_cfg["max_search_rounds"]
                effective_max_rounds = max_rounds + 1
                refinement_used = False

                # ── Phase 0: Document Targeting ─────────────────────
                target_docs = []
                target_filenames = []
                if pipe_cfg.get("enable_document_targeting", True):
                    _tdt = _time.time()
                    yield sse("status", message="🎯 Identifying relevant documents...")
                    targeting = orchestrator_target_documents(query, classification)
                    target_docs = targeting.get('target_docs', [])
                    target_filenames = targeting.get('target_filenames', [])
                    target_queries = targeting.get('queries', [])
                    target_reason = targeting.get('reasoning', '')
                    _timings['doc_targeting'] = _time.time() - _tdt

                    if target_docs:
                        # Merge targeted queries with existing search queries
                        for tq in target_queries:
                            if tq not in all_queries:
                                search_queries.append(tq)
                                all_queries.append(tq)

                        target_info = f"\n🎯 Document targeting ({_timings['doc_targeting']:.1f}s):\n"
                        target_info += f"  Target docs: {', '.join(target_docs)}\n"
                        if target_reason:
                            target_info += f"  Reason: {target_reason}\n"
                        target_info += f"  Targeted queries: {target_queries}\n"
                        yield sse("thinking", content=target_info)
                        print(f"  🎯 Target docs: {target_docs}")
                        print(f"  🎯 Target queries: {target_queries}")
                        print(f"  🎯 Target filenames: {target_filenames}")

                evaluator_keywords = []  # Accumulate keywords from evaluator across rounds

                for round_num in range(1, effective_max_rounds + 1):
                    yield sse("status", message=f"🔍 Searching documentation (round {round_num}/{effective_max_rounds})...")

                    _tr = _time.time()

                    # Always do broad search (don't restrict by source)
                    new_docs = multi_query_retrieve(search_queries, top_k=broad_top_k)

                    # Round 1 with targeting: SUPPLEMENT with focused retrieval
                    if round_num == 1 and target_filenames:
                        print(f"  📎 Running focused retrieval for {len(target_filenames)} target docs...")
                        focused_docs = multi_query_retrieve(
                            search_queries, top_k=broad_top_k,
                            source_filter=target_filenames, use_hyde=False)
                        print(f"  📎 Focused retrieval returned {len(focused_docs)} chunks")
                        # Merge focused results without artificial boosting
                        seen_keys = set((d["source"], d["page"], d["text"][:80]) for d in new_docs)
                        added = 0
                        for fd in focused_docs:
                            key = (fd["source"], fd["page"], fd["text"][:80])
                            if key not in seen_keys:
                                new_docs.append(fd)
                                seen_keys.add(key)
                                added += 1
                        print(f"  📎 Broad: {len(new_docs) - added} chunks, Focused supplement: +{added} unique")
                        yield sse("thinking",
                                  content=f"  📎 Broad: {len(new_docs) - added} chunks, "
                                          f"Focused supplement: +{added} unique chunks from target docs\n")

                    # ── Keyword recall: iterative discovery from chunks + evaluator ──
                    import re as _re
                    all_text = query + " " + " ".join(search_queries)
                    if target_queries:
                        all_text += " " + " ".join(target_queries)
                    # Extract D-Bus paths and CamelCase from ALL chunks (fast regex scan)
                    chunk_dbus = []
                    chunk_camel = []
                    for c in new_docs:
                        txt = c["text"][:600]
                        chunk_dbus.extend(_re.findall(r'(?:com|org)\.\w+(?:\.\w+)+', txt))
                        chunk_camel.extend(_re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+\b', txt))
                    dbus_paths = _re.findall(r'(?:com|org)\.\w+(?:\.\w+)+', all_text)
                    camel_ids = [t for t in extract_technical_terms(all_text) if len(t) > 5]
                    # For D-Bus paths like org.ofono.Manager.GetModems, also add
                    # prefix paths (org.ofono.Manager) since methods are separate in text
                    all_dbus = list(set(chunk_dbus + dbus_paths))
                    dbus_expanded = list(all_dbus)
                    for path in all_dbus:
                        parts = path.split('.')
                        if len(parts) > 3:
                            # Add prefix: org.ofono.Manager from org.ofono.Manager.GetModems
                            dbus_expanded.append('.'.join(parts[:-1]))
                    _kr_skip = set(CFG.get("keyword_recall", {}).get("skip_terms", [
                        'METHOD', 'SIGNAL', 'INTERFACE', 'PROPERTY',
                        'SPECIFICATION', 'DESIGN', 'MANAGER', 'SYSTEM',
                        'CONFIGURATION', 'INCLUDE', 'CONNECTIVITY', 'SERVICE',
                        'DESCRIBE', 'DEFINE', 'MANAGEMENT', 'PLATFORM',
                        'DESCRIPTION', 'OBJECT', 'STRING', 'BOOLEAN',
                        'VARIANT', 'PARAMETER', 'PARAMETERS', 'CONTEXT',
                        'CHAPTER', 'SECTION', 'DOCUMENT', 'VERSION',
                        'INTRODUCTION', 'REFERENCE', 'REVISION', 'PRESENTATION',
                        'PROCESSING', 'APPLICABLE', 'TERMINOLOGY', 'ABREVIATIONS']))
                    # Extract CamelCase from parenthetical phrases in query
                    # e.g., "(Access Point Name)" → "AccessPointName"
                    import string as _string
                    _strip_chars = _string.punctuation
                    camel_variants = []
                    _all_text_for_parens = query + " " + " ".join(search_queries)
                    for paren_match in _re.findall(r'\(([A-Z][^)]{2,40})\)', _all_text_for_parens):
                        pwords = [w.strip(_strip_chars) for w in paren_match.split() if w.strip(_strip_chars)]
                        if 2 <= len(pwords) <= 5:
                            camel_p = ''.join(w.capitalize() for w in pwords)
                            if len(camel_p) > 4 and '-' not in camel_p:
                                camel_variants.append(camel_p)
                    # Merge all sources: query terms, chunk terms, evaluator keywords
                    keyword_terms = list(set(
                        t for t in dbus_expanded + camel_ids + chunk_camel + evaluator_keywords
                        if t.upper() not in _kr_skip and len(t) > 3
                    ))
                    # Separate targeted KR for parenthetical CamelCase terms
                    # Uses high top_k so limit (top_k*3) covers all results
                    # and per-source cap correctly finds rare non-JIRA chunks
                    if camel_variants:
                        _cv_unique = list(set(camel_variants) - set(keyword_terms))
                        if _cv_unique:
                            cv_docs = keyword_recall(_cv_unique, top_k=60)
                            _cv_seen = set((d["source"], d["page"], d["text"][:80]) for d in new_docs)
                            for cd in cv_docs:
                                ckey = (cd["source"], cd["page"], cd["text"][:80])
                                if ckey not in _cv_seen:
                                    cd["_from_kr"] = True
                                    new_docs.append(cd)
                                    _cv_seen.add(ckey)
                    if keyword_terms:
                        kr_docs = keyword_recall(keyword_terms, top_k=30)
                        kr_seen = set((d["source"], d["page"], d["text"][:80]) for d in new_docs)
                        kr_added = 0
                        for kd in kr_docs:
                            key = (kd["source"], kd["page"], kd["text"][:80])
                            if key not in kr_seen:
                                kd["_from_kr"] = True
                                new_docs.append(kd)
                                kr_seen.add(key)
                                kr_added += 1
                        if kr_added:
                            yield sse("thinking",
                                      content=f"  🔑 Keyword recall: +{kr_added} chunks for {keyword_terms[:8]}...\n")
                            print(f"  🔑 KR round {round_num}: +{kr_added} for {keyword_terms[:8]}...")

                        # Second-pass KR: extract new CamelCase from KR'd chunks
                        # to discover domain-specific terms (e.g. "CONFIG" KR → finds "WlanConfig")
                        _kr_new_camel = []
                        for kd in kr_docs:
                            _kr_new_camel.extend(_re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+\b', kd["text"][:600]))
                        _kr_new_terms = [t for t in set(_kr_new_camel)
                                         if t not in set(keyword_terms) and t.upper() not in _kr_skip and len(t) > 5]
                        if _kr_new_terms:
                            kr2_docs = keyword_recall(_kr_new_terms, top_k=15)
                            kr2_added = 0
                            for kd in kr2_docs:
                                key = (kd["source"], kd["page"], kd["text"][:80])
                                if key not in kr_seen:
                                    kd["_from_kr"] = True
                                    new_docs.append(kd)
                                    kr_seen.add(key)
                                    kr2_added += 1
                            if kr2_added:
                                print(f"  🔑 KR2 round {round_num}: +{kr2_added} for {_kr_new_terms[:6]}...")
                    # Merge user's personal document chunks (isolated collection)
                    if chat_user_id:
                        user_chunks = _query_user_collection(chat_user_id, search_queries, top_k=max(5, broad_top_k // 3))
                        if user_chunks:
                            # Boost user uploads: user explicitly uploaded these docs,
                            # so they should rank higher. Apply 0.7x distance multiplier.
                            USER_UPLOAD_BOOST = 0.7
                            for uc in user_chunks:
                                uc["distance"] = uc["distance"] * USER_UPLOAD_BOOST
                            new_docs.extend(user_chunks)
                    # Filter excluded documents
                    if excluded_docs:
                        new_docs = [d for d in new_docs if d["source"] not in excluded_docs]
                    _timings[f'retrieve_r{round_num}'] = _time.time() - _tr
                    for d in new_docs:
                        key = (d["source"], d["page"], d["text"][:80])
                        if key not in all_chunks or d["distance"] < all_chunks[key]["distance"]:
                            # Preserve _from_kr flag if existing chunk had it
                            if key in all_chunks and all_chunks[key].get("_from_kr"):
                                d["_from_kr"] = True
                            all_chunks[key] = d
                        elif d.get("_from_kr") and key in all_chunks:
                            all_chunks[key]["_from_kr"] = True

                    # Build final_chunks with per-source diversity
                    sorted_all = sorted(all_chunks.values(), key=lambda d: d["distance"])
                    max_per_src = max(2, broad_top_k // 5)

                    final_chunks = []
                    _src_counts = {}
                    for d in sorted_all:
                        src = d["source"]
                        _src_counts[src] = _src_counts.get(src, 0) + 1
                        if _src_counts[src] <= max_per_src:
                            final_chunks.append(d)
                        if len(final_chunks) >= broad_top_k:
                            break
                    final_chunks.sort(key=lambda d: d["distance"])

                    # Guarantee target docs get representation in final_chunks
                    if target_filenames:
                        fc_sources = set(d["source"] for d in final_chunks)
                        target_missing = [f for f in target_filenames if f not in fc_sources]
                        if target_missing:
                            for tf in target_missing:
                                tf_chunks = sorted(
                                    [d for d in sorted_all if d["source"] == tf],
                                    key=lambda d: d["distance"]
                                )[:3]
                                final_chunks.extend(tf_chunks)
                            final_chunks.sort(key=lambda d: d["distance"])
                            print(f"  📊 Target doc backfill: added {sum(1 for tf in target_missing for d in sorted_all if d['source'] == tf)} candidates from {target_missing}")

                    # Debug: log source type diversity
                    _jira_count = sum(1 for d in final_chunks if _is_jira_source(d["source"]))
                    _other_count = len(final_chunks) - _jira_count
                    print(f"  📊 final_chunks: {len(final_chunks)} total, {_jira_count} jira, {_other_count} other")

                    # ── Low-relevance auto-retry ───────────────────────
                    best_rel = (1 - final_chunks[0]["distance"]) if final_chunks else 0
                    if best_rel < 0.55 and round_num == 1 and not refinement_used:
                        refinement_used = True
                        yield sse("status", message="⚙️ Low relevance — generating better queries...")
                        yield sse("thinking", content=f"📚 Round {round_num}: best relevance only {int(best_rel*100)}%, auto-refining queries...\n")
                        (ref_action, _, ref_meta), ref_raw = orchestrator_decide(query, history)
                        new_qs = ref_meta.get('queries', []) if ref_action == 'search' else []
                        if new_qs:
                            search_queries = new_qs
                            all_queries.extend(new_qs)
                            yield sse("thinking", content=f"  New queries: {new_qs}\n")
                            continue

                    # Emit sources
                    sources = [{"source": d["source"], "page": d["page"],
                                "distance": d["distance"], "preview": d["text"][:200]}
                               for d in final_chunks]
                    yield sse("sources", sources=sources)

                    retrieval_info = f"📚 Round {round_num}: {len(final_chunks)} chunks from queries:\n"
                    for q in search_queries:
                        retrieval_info += f"  • \"{q}\"\n"
                    for i, d in enumerate(final_chunks[:12]):
                        rel = round((1 - d["distance"]) * 100)
                        retrieval_info += f"  {i+1}. {d['source']} p{d['page']} ({rel}%)\n"
                    yield sse("thinking", content=retrieval_info)

                    # ── Hybrid scoring: blend RAG distance with model ranking ───
                    skip_score = pipe_cfg.get("skip_score", False)
                    eval_size = min(pipe_cfg.get("eval_size", 25), len(final_chunks))
                    rank_chunks = final_chunks[:eval_size]
                    n = len(rank_chunks)

                    if skip_score:
                        # Use RAG distance order directly (no LLM scoring call)
                        _timings[f'rank_r{round_num}'] = 0.0
                        blended = [(c, i + 1, i + 1, i + 1) for i, c in enumerate(rank_chunks)]
                    else:
                        yield sse("status", message="📊 Orchestrator ranking chunks...")
                        _ts = _time.time()
                        model_ranks = orchestrator_score(query, rank_chunks)
                        _timings[f'rank_r{round_num}'] = _time.time() - _ts

                        rag_ranks = list(range(1, n + 1))

                        blended = []
                        for i, c in enumerate(rank_chunks):
                            rag_r = rag_ranks[i]
                            model_r = model_ranks[i]
                            combined = 0.5 * rag_r + 0.5 * model_r
                            blended.append((c, combined, rag_r, model_r))

                        blended.sort(key=lambda x: x[1])

                    eval_blend = blended[:n]
                    eval_chunks = [c for c, cb, rr, mr in eval_blend]

                    # Guarantee target docs get adequate representation in eval_chunks
                    # Prefer content-diverse chunks matching evaluator keywords
                    if target_filenames:
                        ec_source_counts = {}
                        for c in eval_chunks:
                            ec_source_counts[c["source"]] = ec_source_counts.get(c["source"], 0) + 1
                        ec_keys = set((c["source"], c["page"]) for c in eval_chunks)
                        eval_kw = set(k.lower() for k in evaluator_keywords if len(k) > 3) if evaluator_keywords else set()

                        import re as _re
                        def _extract_kw_values(txt, keywords):
                            """Extract value after keyword: 'wlanconfig=ap' from '"WlanConfig":"ap"'."""
                            vals = set()
                            tl = txt.lower()
                            for kw in keywords:
                                idx = tl.find(kw)
                                while idx >= 0:
                                    after = tl[idx+len(kw):idx+len(kw)+30]
                                    m = _re.search(r'["\':=\s]+([a-z0-9_.-]+)', after)
                                    if m:
                                        vals.add(f"{kw}={m.group(1)}")
                                    idx = tl.find(kw, idx + 1)
                            return frozenset(vals)

                        for tf in target_filenames:
                            current = ec_source_counts.get(tf, 0)
                            if current < 3:
                                need = 3 - current
                                tf_all = [d for d in all_chunks.values()
                                          if d["source"] == tf and (d["source"], d["page"]) not in ec_keys]
                                for d in tf_all:
                                    d["_kw_hits"] = sum(1 for k in eval_kw if k in d.get("text", "").lower())
                                    d["_kw_vals"] = _extract_kw_values(d.get("text", ""), eval_kw)
                                kw_hits = sorted([d for d in tf_all if d.get("_kw_hits", 0) > 0],
                                                 key=lambda d: (-d["_kw_hits"], d["distance"]))
                                # Two-pass value-diverse selection: NEW values first, then page diversity
                                seen_vals = set()
                                seen_pages = set()
                                val_diverse = []
                                page_diverse = []
                                for d in kw_hits:
                                    new_vals = d["_kw_vals"] - seen_vals
                                    if new_vals:
                                        val_diverse.append(d)
                                        seen_vals.update(d["_kw_vals"])
                                        seen_pages.add(d["page"])
                                    elif d["page"] not in seen_pages:
                                        page_diverse.append(d)
                                        seen_pages.add(d["page"])
                                diverse_picks = val_diverse[:need]
                                if len(diverse_picks) < need:
                                    diverse_picks.extend(page_diverse[:need - len(diverse_picks)])
                                if len(diverse_picks) < need:
                                    rest = sorted([d for d in tf_all if d["page"] not in seen_pages],
                                                  key=lambda d: d["distance"])
                                    diverse_picks.extend(rest[:need - len(diverse_picks)])
                                tf_candidates = diverse_picks[:need]
                                if tf_candidates:
                                    eval_chunks.extend(tf_candidates)
                                    for c in tf_candidates:
                                        ec_keys.add((c["source"], c["page"]))
                                    pages = [c["page"] for c in tf_candidates]
                                    vals = set()
                                    for c in tf_candidates:
                                        vals.update(c.get("_kw_vals", set()))
                                    print(f"  📊 Target doc inject: {tf[:40]} +{len(tf_candidates)} pages {pages} vals={vals} (was {current})")

                    # Guarantee keyword-recall sources get content-diverse representation
                    ec_source_counts2 = {}
                    for c in eval_chunks:
                        ec_source_counts2[c["source"]] = ec_source_counts2.get(c["source"], 0) + 1
                    ec_keys2 = set((c["source"], c["page"]) for c in eval_chunks)
                    eval_kw2 = set(k.lower() for k in evaluator_keywords if len(k) > 3) if evaluator_keywords else set()
                    kr_sources = {}
                    for c in all_chunks.values():
                        if c.get("_from_kr"):
                            kr_sources.setdefault(c["source"], []).append(c)
                    for src, chunks in kr_sources.items():
                        current = ec_source_counts2.get(src, 0)
                        if current < 3:
                            need = 3 - current
                            avail = [c for c in chunks if (c["source"], c["page"]) not in ec_keys2]
                            for c in avail:
                                txt = c.get("text", "").lower()
                                c["_kw_score"] = sum(1 for k in eval_kw2 if k in txt)
                                c["_kw_vals"] = _extract_kw_values(c.get("text", ""), eval_kw2)
                            # Two-pass value-diverse: NEW values first, then page diversity
                            avail.sort(key=lambda d: (-d.get("_kw_score", 0), d["distance"]))
                            seen_vals = set()
                            seen_pg = set()
                            val_div = []
                            pg_div = []
                            for c in avail:
                                new_vals = c.get("_kw_vals", set()) - seen_vals
                                if new_vals:
                                    val_div.append(c)
                                    seen_vals.update(c.get("_kw_vals", set()))
                                    seen_pg.add(c["page"])
                                elif c["page"] not in seen_pg:
                                    pg_div.append(c)
                                    seen_pg.add(c["page"])
                            diverse = val_div[:need]
                            if len(diverse) < need:
                                diverse.extend(pg_div[:need - len(diverse)])
                            candidates = diverse[:need]
                            if candidates:
                                for c in candidates:
                                    c["_guaranteed"] = True
                                eval_chunks.extend(candidates)
                                for c in candidates:
                                    ec_keys2.add((c["source"], c["page"]))
                                pages = [c["page"] for c in candidates]
                                print(f"  📊 KR source inject: {src[:40]} +{len(candidates)} pages {pages} (was {current})")

                    # Count by tag categories for display
                    tag_counts = {}
                    for c, cb, rr, mr in eval_blend:
                        chunk_tags_str = c.get("tags", "")
                        for t in (chunk_tags_str.split(",") if chunk_tags_str else ["untagged"]):
                            t = t.strip()
                            if t:
                                tag_counts[t] = tag_counts.get(t, 0) + 1
                    tag_summary = " + ".join(f"{cnt} {tag}" for tag, cnt in sorted(tag_counts.items(), key=lambda x: -x[1]))

                    # Show hybrid ranking in thinking panel
                    rank_info = f"\n📊 Hybrid ranking ({len(eval_chunks)} chunks, {tag_summary}):\n"
                    for i, (c, cb, rr, mr) in enumerate(eval_blend[:15], 1):
                        rel = round((1 - c["distance"]) * 100)
                        chunk_tags_str = c.get("tags", "")
                        src_icon = "🎫" if _is_jira_source(c["source"]) else "📄"
                        rank_info += f"  {i}. {src_icon} {c['source']} p{c['page']} — RAG#{rr} Model#{mr} → combined:{cb:.1f} ({rel}%)\n"
                    if len(eval_blend) > 15:
                        rank_info += f"  ... and {len(eval_blend) - 15} more\n"
                    yield sse("thinking", content=rank_info)

                    # ── Evaluate top chunks (or skip for speed) ───────
                    skip_evaluate = pipe_cfg.get("skip_evaluate", False)
                    if skip_evaluate:
                        # Skip LLM evaluation — use top ranked chunks directly
                        action = 'escalate'
                        escalate_reason = "skip_evaluate (fast mode)"
                        content = ""
                        meta = {'best_chunks': list(range(1, min(6, len(eval_chunks) + 1)))}
                        raw_eval = ""
                        _timings[f'evaluate_r{round_num}'] = 0.0
                        print(f"  ⚡ Round {round_num}: skipped evaluate (fast mode)")
                        yield sse("thinking", content=f"\n⚡ Fast mode: skipping evaluation, using top ranked chunks\n")
                    else:
                        yield sse("status", message="🤖 Evaluating retrieved information...")
                        _te = _time.time()
                        (action, content, meta), raw_eval = orchestrator_evaluate(
                            query, eval_chunks, round_num, effective_max_rounds, all_queries,
                            pipe_cfg_override=pipe_cfg)
                        _timings[f'evaluate_r{round_num}'] = _time.time() - _te
                        print(f"  🤖 Round {round_num} evaluation: {action} ({len(raw_eval)} chars)")

                    # ── Force-escalate logic ────────────────────────────
                    escalate_reason_check = None if skip_evaluate else None
                    if not skip_evaluate:
                        escalate_reason = None
                        if action == 'escalate':
                            escalate_reason = "orchestrator"
                        elif action == 'done':
                            escalate_reason = "force (model said done)"
                            action = 'escalate'
                        elif action == 'search':
                            if round_num >= effective_max_rounds:
                                escalate_reason = "force (max rounds, model wanted more data)"
                                action = 'escalate'
                            else:
                                new_qs = meta.get('queries', [])
                                eval_kws = meta.get('keywords', [])
                                if eval_kws:
                                    evaluator_keywords.extend(eval_kws)
                                    print(f"  🏷️ Evaluator keywords: {eval_kws}")
                                if new_qs:
                                    search_queries = new_qs
                                    all_queries.extend(new_qs)
                                    yield sse("thinking", content=f"\n🤖 Evaluation (round {round_num}): search\n")
                                    yield sse("thinking", content=f"  Orchestrator requested more data. New queries: {new_qs}\n")
                                    continue
                                else:
                                    escalate_reason = "force (search but no queries)"
                                    action = 'escalate'

                    # For force-escalate: extract BEST markers from raw text
                    if escalate_reason and escalate_reason.startswith("force"):
                        if not isinstance(meta, dict):
                            meta = {}
                        best_match = re.search(r'\[BEST[:\s]*([\d,\s]+)\]', raw_eval)
                        if best_match:
                            best_nums = [int(n.strip()) for n in best_match.group(1).split(',')
                                         if n.strip().isdigit()]
                            meta['best_chunks'] = best_nums
                        else:
                            excerpt_refs = [int(m.group(1)) for m in re.finditer(r'[Ee]xcerpt\s+(\d+)', raw_eval)]
                            if excerpt_refs:
                                meta['best_chunks'] = list(dict.fromkeys(excerpt_refs))
                            else:
                                meta.setdefault('best_chunks', [])
                        if not content or len(content.strip()) < 10:
                            content = raw_eval

                    # Clean stale markers from draft
                    if content:
                        content = re.sub(r'\[/?SEARCH\]', '', content).strip()
                        content = _strip_markers(content)

                    eval_display = f"\n🤖 Evaluation (round {round_num}): {escalate_reason or action}\n"
                    if escalate_reason and escalate_reason.startswith("force"):
                        eval_display += f"⚠️ Orchestrator did not escalate cleanly — using best available chunks\n"
                    yield sse("thinking", content=eval_display)

                    if action == 'expand':
                        expand_indices = meta.get('expand_indices', [])
                        yield sse("thinking", content=f"\n🔎 Deep-expanding excerpts: {expand_indices}\n")
                        yield sse("status", message=f"🔎 Expanding context for excerpts {expand_indices}...")

                        expanded_set = set()
                        for ei in expand_indices:
                            if 0 < ei <= len(eval_chunks):
                                c = eval_chunks[ei - 1]
                                full_text = deep_expand_chunk(c["source"], c["page"], max_tokens=800)
                                if full_text:
                                    eval_chunks[ei - 1] = {**c, "text": full_text, "_expanded": True}
                                    expanded_set.add(ei)
                                    yield sse("thinking",
                                              content=f"  ✅ Expanded excerpt {ei}: {c['source']} p{c['page']} ({len(full_text)} chars)\n")

                        yield sse("status", message="🤖 Re-evaluating with expanded context...")
                        _te2 = _time.time()
                        (action, content, meta), raw_eval = orchestrator_evaluate(
                            query, eval_chunks, max_rounds, max_rounds, all_queries,
                            pipe_cfg_override=pipe_cfg)
                        _timings[f'reeval_r{round_num}'] = _time.time() - _te2
                        yield sse("thinking", content=f"\n🤖 Re-evaluation: {action}\n{raw_eval}\n")

                        if action in ('expand', 'done'):
                            action = 'escalate'
                            if not isinstance(meta, dict):
                                meta = {}
                            meta.setdefault('best_chunks', list(expanded_set))

                        if not isinstance(meta, dict):
                            meta = {}
                        meta['_expanded_indices'] = expanded_set

                    if action == 'escalate':
                        best_indices = meta.get('best_chunks', [])
                        expanded_indices = meta.get('_expanded_indices', set())
                        eval_context_mode = meta.get('context_mode', 'auto')
                        expert_top_k = pipe_cfg["expert_top_k"]

                        # Scale expert_top_k based on context mode
                        if eval_context_mode == "comprehensive":
                            expert_top_k = max(expert_top_k, 50)
                            print(f"  📐 Comprehensive mode: expert_top_k boosted to {expert_top_k}")
                        elif eval_context_mode == "diverse":
                            expert_top_k = max(expert_top_k, 30)
                            print(f"  📐 Diverse mode: expert_top_k boosted to {expert_top_k}")
                        else:
                            print(f"  📐 Focused mode: expert_top_k={expert_top_k}")

                        # Scale expert chunks proportionally to user's chunk count
                        if chunk_count:
                            try:
                                user_k = int(chunk_count)
                                if user_k <= 10:
                                    expert_top_k = min(expert_top_k, 5)
                                elif user_k >= 50:
                                    expert_top_k = max(expert_top_k, 20)
                            except ValueError:
                                pass
                        curated_by_orchestrator = bool(best_indices)

                        # ── Auto-expand top chunks before expert ──────
                        auto_expand_count = pipe_cfg.get("auto_expand_count", 3)
                        auto_expanded = 0
                        for i, c in enumerate(eval_chunks):
                            if auto_expanded >= auto_expand_count:
                                break
                            if c.get("_expanded"):
                                auto_expanded += 1
                                continue
                            if c.get("user_upload") and chat_user_id:
                                # Expand user chunks from their private collection
                                full_text = _expand_user_chunk(chat_user_id, c["source"], c["page"])
                            else:
                                full_text = deep_expand_chunk(c["source"], c["page"], max_tokens=800)
                            if full_text and len(full_text) > len(c.get("text", "")):
                                eval_chunks[i] = {**c, "text": full_text, "_expanded": True}
                                auto_expanded += 1

                        # Build expert chunks - fill remaining slots from the pool
                        # with source-type diversity enforcement
                        expert_chunks = []
                        used = set()

                        if best_indices:
                            for idx in best_indices:
                                if 0 < idx <= len(eval_chunks):
                                    expert_chunks.append(eval_chunks[idx - 1])
                                    used.add(idx)

                        for i, c in enumerate(eval_chunks):
                            if c.get("_expanded") and (i + 1) not in used:
                                expert_chunks.append(c)
                                used.add(i + 1)

                        # Guarantee user-uploaded chunks get reserved expert slots
                        # (user explicitly uploaded these docs for their queries)
                        user_upload_chunks = [(i, c) for i, c in enumerate(eval_chunks)
                                              if c.get("user_upload") and (i + 1) not in used]
                        if user_upload_chunks:
                            user_upload_chunks.sort(key=lambda x: x[1]["distance"])
                            max_user_slots = max(3, expert_top_k // 3)
                            for i, c in user_upload_chunks[:max_user_slots]:
                                expert_chunks.append(c)
                                used.add(i + 1)

                        bonus_count = len(expert_chunks)
                        remaining_slots = expert_top_k - len(expert_chunks)

                        remaining_pool = [c for i, c in enumerate(eval_chunks)
                                          if (i + 1) not in used]

                        # Debug: show all sources in eval_chunks vs expert
                        eval_sources = {}
                        for c in eval_chunks:
                            s = c["source"][:40]
                            eval_sources[s] = eval_sources.get(s, 0) + 1
                        pool_sources = {}
                        for c in remaining_pool:
                            s = c["source"][:40]
                            pool_sources[s] = pool_sources.get(s, 0) + 1
                        print(f"  📊 eval_chunks sources ({len(eval_chunks)}): {eval_sources}")
                        print(f"  📊 remaining_pool sources ({len(remaining_pool)}): {pool_sources}")
                        print(f"  📊 expert pre-fill ({len(expert_chunks)}): slots={remaining_slots}")

                        # Boost chunks matching evaluator keywords into priority slots
                        if evaluator_keywords and remaining_slots > 0:
                            kw_lower = set(k.lower() for k in evaluator_keywords if len(k) > 4)
                            # Only boost from sources not already well-represented
                            expert_sources = {}
                            for c in expert_chunks:
                                s = c["source"]
                                expert_sources[s] = expert_sources.get(s, 0) + 1
                            kw_priority = []
                            for c in remaining_pool:
                                txt = c.get("text", "").lower()
                                src = c["source"]
                                # Only boost if source has <2 chunks in expert already
                                if expert_sources.get(src, 0) < 2 and any(k in txt for k in kw_lower):
                                    kw_priority.append(c)
                            # Source-diverse selection: guarantee 1 per matching source first
                            kw_by_source = {}
                            for c in kw_priority:
                                s = c["source"]
                                if s not in kw_by_source or c["distance"] < kw_by_source[s]["distance"]:
                                    kw_by_source[s] = c
                            # Start with best-per-source, then fill with remaining by distance
                            source_firsts = sorted(kw_by_source.values(), key=lambda d: d["distance"])
                            source_first_ids = set(id(c) for c in source_firsts)
                            remainder = sorted([c for c in kw_priority if id(c) not in source_first_ids],
                                               key=lambda d: d["distance"])
                            kw_ordered = source_firsts + remainder
                            max_kw_slots = min(len(kw_ordered), 5)
                            boosted_set = set()
                            for c in kw_ordered[:max_kw_slots]:
                                # Mark underrepresented-source kw-boosts for priority placement
                                if expert_sources.get(c["source"], 0) < 2:
                                    c["_guaranteed"] = True
                                expert_chunks.append(c)
                                boosted_set.add(id(c))
                                expert_sources[c["source"]] = expert_sources.get(c["source"], 0) + 1
                            remaining_slots = expert_top_k - len(expert_chunks)
                            remaining_pool = [c for c in remaining_pool if id(c) not in boosted_set]
                            if kw_ordered:
                                print(f"  🔑 Keyword-boosted {min(max_kw_slots, len(kw_ordered))}/{len(kw_ordered)} chunks ({len(kw_by_source)} sources) into expert")

                        # Guarantee source diversity: ensure underrepresented
                        # sources from eval_chunks get at least 2 expert slots each
                        remaining_slots = expert_top_k - len(expert_chunks)
                        if remaining_slots > 0:
                            expert_source_counts = {}
                            for c in expert_chunks:
                                s = c["source"]
                                expert_source_counts[s] = expert_source_counts.get(s, 0) + 1
                            # Find sources in pool with <3 chunks in expert
                            underrep_chunks = {}
                            for c in remaining_pool:
                                src = c["source"]
                                if expert_source_counts.get(src, 0) < 3:
                                    underrep_chunks.setdefault(src, []).append(c)
                            if underrep_chunks:
                                # Round-robin: 1 per source each round, up to 3
                                guaranteed_list = []
                                for rnd in range(3):
                                    for src, chunks in underrep_chunks.items():
                                        chunks.sort(key=lambda d: d["distance"])
                                        need = 3 - expert_source_counts.get(src, 0)
                                        if rnd < need and rnd < len(chunks):
                                            chunks[rnd]["_guaranteed"] = True
                                            guaranteed_list.append(chunks[rnd])
                                # Cap at remaining_slots (no artificial small cap)
                                max_guarantee = min(len(guaranteed_list), remaining_slots)
                                g_ids = set()
                                for c in guaranteed_list[:max_guarantee]:
                                    expert_chunks.append(c)
                                    g_ids.add(id(c))
                                remaining_pool = [c for c in remaining_pool if id(c) not in g_ids]
                                print(f"  🔑 Source diversity: guaranteed {max_guarantee} chunks from {set(c['source'][:30] for c in guaranteed_list[:max_guarantee])}")

                        # Fill remaining slots with source diversity enforcement
                        remaining_pool.sort(key=lambda d: d["distance"])
                        # Track per-source counts including already-selected chunks
                        source_counts = {}
                        for c in expert_chunks:
                            s = c["source"]
                            source_counts[s] = source_counts.get(s, 0) + 1
                        max_per_source = 10  # cap per source in expert
                        diverse_fill = []
                        overflow = []
                        for c in remaining_pool:
                            s = c["source"]
                            if source_counts.get(s, 0) < max_per_source:
                                diverse_fill.append(c)
                                source_counts[s] = source_counts.get(s, 0) + 1
                            else:
                                overflow.append(c)
                        # Fill with diverse first, then overflow if still room
                        expert_chunks.extend(diverse_fill[:max(0, remaining_slots)])
                        if len(diverse_fill) < remaining_slots:
                            expert_chunks.extend(overflow[:max(0, remaining_slots - len(diverse_fill))])

                        # ── Proactive document exploration ──────────────
                        # For targeted docs, find pages mentioned in expert chunks
                        # and deep-expand adjacent pages to capture full sections
                        if target_filenames:
                            existing_keys = set((c["source"], c["page"]) for c in expert_chunks)
                            explored = 0
                            max_explore = pipe_cfg.get("doc_explore_slots", 8)
                            # For comprehensive (list-all), explore more pages
                            if eval_context_mode == "comprehensive":
                                max_explore = max(max_explore, 20)
                            # Explore FORWARD first (continuation pages) then backward
                            offsets = [1, 2, 3, 4, 5, 6, 7, -1, -2, -3]
                            source_chunks = {}
                            _debug_api_chunks = []
                            for c in expert_chunks:
                                src = c["source"]
                                in_target = src in target_filenames
                                if "P216166" in src:
                                    _debug_api_chunks.append(f"p{c['page']} in_target={in_target} src={repr(src[:60])}")
                                if in_target:
                                    key = src
                                    if key not in source_chunks:
                                        source_chunks[key] = []
                                    source_chunks[key].append(c)
                            if _debug_api_chunks:
                                print(f"    🔭 API spec chunks in expert: {_debug_api_chunks}")
                            print(f"    🔭 Exploration sources: {list(source_chunks.keys())}, pages: " +
                                  str({k: [c['page'] for c in v] for k,v in source_chunks.items()}))
                            if source_chunks:
                                # Explore from ALL origin pages per source, not just the best one
                                n_sources = max(1, len(source_chunks))
                                per_source = max(5, max_explore // n_sources)
                                source_explored = {s: 0 for s in source_chunks}
                                for src in source_chunks:
                                    # Get unique origin pages sorted by distance
                                    seen_origins = set()
                                    raw_origins = []
                                    for c in sorted(source_chunks[src], key=lambda x: x["distance"]):
                                        if c["page"] not in seen_origins:
                                            seen_origins.add(c["page"])
                                            raw_origins.append(c)
                                    # Deduplicate nearby origins: skip if within ±3 pages of kept origin
                                    origins = []
                                    kept_pages = []
                                    for o in raw_origins:
                                        if not any(abs(o["page"] - kp) <= 3 for kp in kept_pages):
                                            origins.append(o)
                                            kept_pages.append(o["page"])
                                    if len(origins) < len(raw_origins):
                                        print(f"    🔭 {src[:40]}: deduped origins {[o['page'] for o in raw_origins]} → {[o['page'] for o in origins]}")
                                    for origin in origins:
                                        if source_explored[src] >= per_source or explored >= max_explore:
                                            break
                                        for offset in offsets:
                                            if source_explored[src] >= per_source or explored >= max_explore:
                                                break
                                            neighbor_page = origin["page"] + offset
                                            if neighbor_page >= 0 and (origin["source"], neighbor_page) not in existing_keys:
                                                nbr_text = deep_expand_chunk(origin["source"], neighbor_page, max_tokens=600)
                                                if nbr_text and len(nbr_text) > 50:
                                                    expert_chunks.append({
                                                        "text": nbr_text,
                                                        "source": origin["source"],
                                                        "page": neighbor_page,
                                                        "chunk_index": -1,
                                                        "tags": origin.get("tags", ""),
                                                        "distance": origin["distance"] + 0.01,
                                                        "_expanded": True,
                                                        "_explored": True,
                                                    })
                                                    explored += 1
                                                    source_explored[src] += 1
                                                existing_keys.add((origin["source"], neighbor_page))
                                    print(f"    🔭 {src}: explored from origins {[o['page'] for o in origins[:8]]}, "
                                          f"found {source_explored.get(src,0)} pages")
                            if explored > 0:
                                yield sse("thinking",
                                          content=f"  🔭 Explored {explored} adjacent pages from target docs\n")
                                print(f"  🔭 Explored {explored} adjacent pages from target docs")

                        # Re-sort expert chunks: curated first, then guaranteed diversity,
                        # then ALL remaining chunks sorted by distance (explored mixed in)
                        curated_end = bonus_count
                        curated_part = expert_chunks[:curated_end]
                        rest_part = expert_chunks[curated_end:]
                        # Pull out guaranteed chunks — they must survive token truncation
                        guaranteed_chunks = [c for c in rest_part if c.get("_guaranteed")]
                        rest_non_guaranteed = [c for c in rest_part if not c.get("_guaranteed")]
                        # Sort ALL remaining (explored + non-explored) by distance
                        rest_non_guaranteed.sort(key=lambda c: c["distance"])
                        # Guaranteed diversity chunks placed right after curated
                        # so they survive token truncation
                        expert_chunks = curated_part + guaranteed_chunks + rest_non_guaranteed

                        # ── Inject previous-turn chunks for follow-up continuity ──
                        _prev_injected = 0
                        if previous_chunks:
                            existing_keys = set((c["source"], str(c["page"])) for c in expert_chunks)
                            max_prev_slots = max(3, expert_top_k // 3)
                            for pc in previous_chunks[:max_prev_slots]:
                                pc_key = (pc.get("source", ""), str(pc.get("page", "")))
                                if pc_key in existing_keys:
                                    # Already present — just mark it
                                    for c in expert_chunks:
                                        if c["source"] == pc_key[0] and str(c["page"]) == pc_key[1]:
                                            c["_from_previous"] = True
                                            break
                                    continue
                                # Fetch this chunk from ChromaDB
                                prev_text = deep_expand_chunk(pc.get("source", ""), pc.get("page", ""),
                                                               max_tokens=800)
                                if prev_text:
                                    prev_chunk = {
                                        "text": prev_text,
                                        "source": pc.get("source", ""),
                                        "page": pc.get("page", "?"),
                                        "chunk_index": -1,
                                        "tags": pc.get("tags", ""),
                                        "distance": 0.5,
                                        "_from_previous": True,
                                        "_expanded": True,
                                    }
                                    expert_chunks.append(prev_chunk)
                                    existing_keys.add(pc_key)
                                    _prev_injected += 1
                            if _prev_injected > 0:
                                print(f"  📎 Injected {_prev_injected} previous-turn chunks into expert context")

                        n_expanded = sum(1 for c in expert_chunks if c.get("_expanded"))
                        n_previous = sum(1 for c in expert_chunks if c.get("_from_previous"))
                        # Count by tag categories
                        tag_counts_expert = {}
                        for c in expert_chunks:
                            ct = c.get("tags", "")
                            for t in (ct.split(",") if ct else ["untagged"]):
                                t = t.strip()
                                if t:
                                    tag_counts_expert[t] = tag_counts_expert.get(t, 0) + 1
                        tag_summary_expert = " + ".join(f"{cnt} {tag}" for tag, cnt in sorted(tag_counts_expert.items(), key=lambda x: -x[1]))

                        context_info = f"\n🎯 Expert receives {len(expert_chunks)} chunks ({tag_summary_expert})"
                        if n_expanded:
                            context_info += f" + {n_expanded} expanded"
                        if n_previous:
                            context_info += f" + {n_previous} from previous turn"
                        context_info += "\n"
                        for ci, c in enumerate(expert_chunks, 1):
                            rel = round((1 - c["distance"]) * 100)
                            ct = c.get("tags", "")
                            src_icon = "🎫" if _is_jira_source(c["source"]) else "📄"
                            if c.get("user_upload"):
                                src_icon = "📤"
                            if c.get("_from_previous"):
                                tag = "🔄"
                            elif c.get("_expanded"):
                                tag = "🔎"
                            elif curated_by_orchestrator and ci <= bonus_count:
                                tag = "⭐"
                            else:
                                tag = src_icon
                            context_info += f"  {tag} {ci}. {c['source']} p{c['page']} ({rel}%)\n"
                        yield sse("thinking", content=context_info)
                        print(context_info)  # Debug: show what expert receives

                        # Send expert_context SSE for the UI
                        expert_ctx_list = []
                        for ci, c in enumerate(expert_chunks, 1):
                            ct = c.get("tags", "")
                            expert_ctx_list.append({
                                "index": ci,
                                "source": c["source"],
                                "page": c["page"],
                                "relevance": round((1 - c["distance"]) * 100),
                                "selected": curated_by_orchestrator and ci <= bonus_count,
                                "expanded": bool(c.get("_expanded")),
                                "previous": bool(c.get("_from_previous")),
                                "tags": ct
                            })
                        yield sse("expert_context", chunks=expert_ctx_list,
                                  curated=curated_by_orchestrator)

                        yield sse("escalate", draft=content)
                        ctx_label = {"comprehensive": "📊 many excerpts, minimal expansion",
                                     "diverse": "🔀 mixed sources, light expansion",
                                     "focused": "🎯 fewer excerpts, full detail"}.get(eval_context_mode, "auto")
                        yield sse("status", message=f"🧠 Expert analyzing ({ctx_label})...")

                        draft_text = content if content and len(content.strip()) > 50 else ""
                        _tex = _time.time()
                        expert_messages = build_expert_messages(
                            query, content, expert_chunks, history,
                            is_remote=_is_remote,
                            context_mode=eval_context_mode)
                        expert_max_tokens = pipe_cfg["expert_max_tokens"]

                        expert_full_text = ""
                        expert_thinking_text = ""
                        _first_token_time = None
                        show_expert_thinking = pipe_cfg.get("expert_thinking_enabled", False)
                        max_think = pipe_cfg.get("expert_max_thinking_tokens", 0)
                        for msg_type, chunk in query_llm_stream(expert_messages, expert_max_tokens,
                                                                cancel_event=cancel,
                                                                max_thinking_tokens=max_think):
                            if cancel.is_set():
                                break
                            if msg_type == "thinking":
                                expert_thinking_text += chunk
                                if show_expert_thinking:
                                    yield sse("thinking", content=chunk)
                            else:
                                if _first_token_time is None:
                                    _first_token_time = _time.time()
                                expert_full_text += chunk
                                yield sse("content", content=chunk)
                        _timings['expert_total'] = _time.time() - _tex
                        if _first_token_time:
                            _timings['expert_ttft'] = _first_token_time - _tex

                        # Fallback: if thinking consumed all tokens
                        if not expert_full_text.strip():
                            draft_text = content if content and len(content.strip()) > 50 else ""
                            thinking_text = expert_thinking_text.strip()

                            if draft_text or thinking_text:
                                source_material = draft_text or thinking_text[-2000:]
                                print(f"  ⚠️ Expert content empty — formatting via fast model ({len(source_material)} chars)")
                                yield sse("thinking", content="\n⚠️ Formatting answer from analysis...\n")
                                yield sse("status", message="📝 Formatting answer...")
                                format_msgs = [
                                    {"role": "system", "content":
                                     "You are a technical documentation assistant. "
                                     "The following is internal analysis for a user's question. "
                                     "Rewrite it as a clear, direct answer for the user. "
                                     "Remove all meta-commentary (Excerpt references, Action, Reasoning, Best Excerpts). "
                                     "Keep technical details (commands, parameters, values) exactly as-is. "
                                     "Use markdown formatting. Be concise."},
                                    {"role": "user", "content":
                                     f"Question: {query}\n\nInternal analysis:\n{source_material}"}
                                ]
                                formatted = query_llm_blocking(format_msgs, max_tokens=CFG["generation"]["format_fallback_max_tokens"], use_fast=True)
                                if formatted and len(formatted.strip()) > 20:
                                    yield sse("content", content=formatted)
                                    expert_full_text = formatted
                                elif draft_text:
                                    yield sse("content", content=draft_text)
                                    expert_full_text = draft_text
                                else:
                                    yield sse("content", content=thinking_text)
                                    expert_full_text = thinking_text

                        # ── Expert search-back ──
                        expert_parsed = parse_orchestrator_response(expert_full_text)
                        expert_wants_search = expert_parsed[0] == 'search'
                        expert_says_insufficient = bool(re.search(
                            r"not (documented|available|found)|no .{0,20}(information|documentation|excerpt)",
                            expert_full_text, re.IGNORECASE))

                        if (expert_wants_search or expert_says_insufficient) and not getattr(generate, '_expert_retried', False):
                            generate._expert_retried = True
                            yield sse("thinking", content="\n🔄 Expert needs more context — searching again...\n")
                            yield sse("status", message="🔍 Expert requested more context, searching...")

                            # Build retry queries from multiple sources
                            retry_queries = []
                            if expert_wants_search:
                                retry_queries.extend(expert_parsed[2].get('queries', []))

                            # Generate fresh queries via orchestrator
                            (ref_action, _, ref_meta), _ = orchestrator_decide(query, history)
                            if ref_action == 'search':
                                retry_queries.extend(ref_meta.get('queries', []))
                            if not retry_queries:
                                retry_queries = [normalize_query(query)]

                            # Clean up over-formatted queries (strip prompt-like prefixes)
                            cleaned_queries = []
                            for rq in retry_queries:
                                rq = re.sub(r'^query \d+[^:]*:\s*', '', rq, flags=re.IGNORECASE).strip().strip('"')
                                if rq and len(rq) > 3:
                                    cleaned_queries.append(rq)
                            retry_queries = cleaned_queries[:5] if cleaned_queries else [normalize_query(query)]

                            yield sse("thinking", content=f"  Retry queries: {retry_queries}\n")

                            # Track which chunks the expert already saw
                            already_seen_keys = set(
                                (c["source"], str(c["page"]), c["text"][:80])
                                for c in expert_chunks
                            )

                            retry_docs = multi_query_retrieve(retry_queries, top_k=broad_top_k)
                            # Merge user's personal chunks for retry too
                            if chat_user_id:
                                user_retry = _query_user_collection(chat_user_id, retry_queries, top_k=max(5, broad_top_k // 3))
                                if user_retry:
                                    USER_UPLOAD_BOOST = 0.7
                                    for uc in user_retry:
                                        uc["distance"] = uc["distance"] * USER_UPLOAD_BOOST
                                    retry_docs.extend(user_retry)
                            if excluded_docs:
                                retry_docs = [d for d in retry_docs if d["source"] not in excluded_docs]

                            # Separate NEW chunks (not in expert's first pass) from old
                            new_chunks = []
                            for d in retry_docs:
                                key = (d["source"], str(d["page"]), d["text"][:80])
                                if key not in already_seen_keys:
                                    new_chunks.append(d)
                                # Also merge into all_chunks for completeness
                                akey = (d["source"], d["page"], d["text"][:80])
                                if akey not in all_chunks or d["distance"] < all_chunks[akey]["distance"]:
                                    all_chunks[akey] = d

                            new_chunks.sort(key=lambda d: d["distance"])
                            n_new = len(new_chunks)

                            yield sse("thinking", content=f"  Found {n_new} new chunks not in previous context\n")

                            # Build retry expert context: keep BEST original chunks + add new ones
                            retry_expert_k = pipe_cfg["expert_top_k"]
                            # Take half from best originals, half from new
                            n_keep_old = max(3, retry_expert_k // 3)
                            n_new_slots = retry_expert_k - n_keep_old

                            # Best originals: expanded ones + orchestrator-selected
                            best_original = [c for c in expert_chunks if c.get("_expanded") or c.get("_from_previous")]
                            best_original.extend([c for c in expert_chunks if c not in best_original])
                            retry_chunks = best_original[:n_keep_old]

                            # Auto-expand new chunks before adding
                            for nc in new_chunks[:n_new_slots]:
                                if nc.get("chunk_index", -1) >= 0:
                                    expanded = deep_expand_chunk(nc["source"], nc["page"], max_tokens=800)
                                    if expanded and len(expanded) > len(nc.get("text", "")):
                                        nc = {**nc, "text": expanded, "_expanded": True}
                                retry_chunks.append(nc)

                            if len(retry_chunks) < retry_expert_k:
                                # Fill remaining from all_chunks pool
                                existing_keys = set((c["source"], str(c["page"]), c["text"][:80]) for c in retry_chunks)
                                for d in sorted(all_chunks.values(), key=lambda d: d["distance"]):
                                    if len(retry_chunks) >= retry_expert_k:
                                        break
                                    key = (d["source"], str(d["page"]), d["text"][:80])
                                    if key not in existing_keys:
                                        retry_chunks.append(d)
                                        existing_keys.add(key)

                            # Augment instead of replace: pass first answer as context
                            first_answer_context = expert_full_text.strip()
                            retry_draft = ""
                            if first_answer_context and "not documented" not in first_answer_context.lower():
                                retry_draft = f"PREVIOUS ANSWER (combine with new excerpts, keep correct info):\n{first_answer_context[:600]}"
                            elif draft_text:
                                retry_draft = draft_text

                            yield sse("replace")
                            yield sse("status", message=f"🧠 Expert re-analyzing with {n_new} new chunks...")

                            expert_messages = build_expert_messages(
                                query, retry_draft, retry_chunks, history,
                                is_remote=_is_remote,
                                context_mode=eval_context_mode)
                            for msg_type, chunk in query_llm_stream(expert_messages, expert_max_tokens,
                                                                    cancel_event=cancel,
                                                                    max_thinking_tokens=max_think):
                                if cancel.is_set():
                                    break
                                if msg_type == "thinking":
                                    expert_thinking_text += chunk
                                    if show_expert_thinking:
                                        yield sse("thinking", content=chunk)
                                else:
                                    yield sse("content", content=chunk)

                        _timings['total'] = _time.time() - _t0
                        timing_str = " | ".join(f"{k}={v:.1f}s" for k, v in _timings.items())
                        print(f"  ⏱️  Timings: {timing_str}")

                        # ── Emit PDF page references for viewer panel ──
                        cited_indices = []
                        combined_text = expert_full_text + " " + expert_thinking_text
                        used_match = re.search(r'USED_EXCERPTS:\s*[\(\[]?([\d,\s\(\)]+)', combined_text)
                        if used_match:
                            for num_str in re.findall(r'\d+', used_match.group(1)):
                                idx = int(num_str) - 1
                                if 0 <= idx < len(expert_chunks) and idx not in cited_indices:
                                    cited_indices.append(idx)
                        for m in re.finditer(r'Excerpt\s+(\d+)', combined_text):
                            idx = int(m.group(1)) - 1
                            if 0 <= idx < len(expert_chunks) and idx not in cited_indices:
                                cited_indices.append(idx)
                        if not cited_indices:
                            cited_indices = list(range(len(expert_chunks)))

                        jira_base = CFG.get("jira", {}).get("base_url", "").rstrip("/")
                        viewer_refs = []
                        seen_keys = set()

                        def add_chunk_ref(c):
                            fname = c["source"]
                            is_user_upload = c.get("user_upload", False)
                            ext = os.path.splitext(fname)[1].lower()
                            is_pdf = ext == '.pdf'
                            is_jira = _is_jira_source(fname)
                            is_image = ext in ('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff')
                            is_text = ext in ('.txt', '.log', '.md', '.rst', '.csv', '.tsv', '.json', '.html', '.htm', '.xml')

                            label = re.sub(r'\.[a-zA-Z0-9]+$', '', fname).replace('_', ' ')
                            if len(label) > 35:
                                label = label[:33] + '…'

                            if is_pdf:
                                page = c.get("page", 1)
                                # User PDFs served from user endpoint, admin PDFs from pdf endpoint
                                from urllib.parse import quote
                                encoded_fname = quote(fname, safe='')
                                file_url = f"api/user/serve/{encoded_fname}" if is_user_upload else f"api/pdf/{encoded_fname}"
                                key = ("pdf", fname, is_user_upload)
                                if key not in seen_keys:
                                    seen_keys.add(key)
                                    viewer_refs.append({
                                        "type": "pdf", "file": fname,
                                        "url": file_url,
                                        "label": ("📤 " if is_user_upload else "") + label,
                                        "pages": [page], "user_upload": is_user_upload,
                                    })
                                else:
                                    for ref in viewer_refs:
                                        if ref.get("file") == fname and ref.get("user_upload") == is_user_upload:
                                            if page not in ref["pages"]:
                                                ref["pages"].append(page)
                            elif is_jira and jira_base:
                                issue_match = re.search(r'\[([A-Z]+-\d+)\]', c["text"][:200])
                                if issue_match:
                                    issue_key_val = issue_match.group(1)
                                    key = ("jira", issue_key_val)
                                    if key not in seen_keys:
                                        seen_keys.add(key)
                                        viewer_refs.append({
                                            "type": "jira", "key": issue_key_val,
                                            "label": issue_key_val,
                                            "url": f"{jira_base}/browse/{issue_key_val}"
                                        })
                            elif is_image and is_user_upload:
                                key = ("image", fname)
                                if key not in seen_keys:
                                    seen_keys.add(key)
                                    viewer_refs.append({
                                        "type": "image", "file": fname,
                                        "url": f"api/user/serve/{fname}",
                                        "label": "📤 " + label, "user_upload": True,
                                    })
                            elif is_text or is_user_upload:
                                # Text-viewable files (txt, md, csv, html, etc.) or any user upload
                                key = ("file", fname, is_user_upload)
                                if key not in seen_keys:
                                    seen_keys.add(key)
                                    file_url = f"api/user/serve/{fname}" if is_user_upload else None
                                    if file_url:
                                        viewer_refs.append({
                                            "type": "text", "file": fname,
                                            "url": file_url,
                                            "label": ("📤 " if is_user_upload else "") + label,
                                            "user_upload": is_user_upload,
                                        })

                        for idx in cited_indices:
                            add_chunk_ref(expert_chunks[idx])
                        for i, c in enumerate(expert_chunks):
                            if i not in cited_indices:
                                add_chunk_ref(c)
                        for ref in viewer_refs:
                            if "pages" in ref:
                                # Put cited pages first (by expert citation order), then rest sorted
                                cited_pages = []
                                other_pages = []
                                for p in ref["pages"]:
                                    # Check if this page was in cited chunks
                                    is_cited = any(
                                        expert_chunks[idx]["source"] == ref.get("file") and expert_chunks[idx].get("page") == p
                                        for idx in cited_indices if idx < len(expert_chunks)
                                    )
                                    if is_cited:
                                        cited_pages.append(p)
                                    else:
                                        other_pages.append(p)
                                ref["pages"] = cited_pages + sorted(other_pages)

                        if viewer_refs:
                            # Sort by citation order — whichever file the expert cited first opens first
                            cited_files = {}
                            for ci_pos, idx in enumerate(cited_indices):
                                if idx < len(expert_chunks):
                                    fname = expert_chunks[idx]["source"]
                                    if fname not in cited_files:
                                        cited_files[fname] = ci_pos
                            def ref_sort_key(r):
                                fname = r.get("file") or r.get("key", "")
                                ci_pos = cited_files.get(fname)
                                if ci_pos is not None:
                                    return (0, ci_pos)
                                return (1, 0)
                            viewer_refs.sort(key=ref_sort_key)
                            yield sse("viewer_refs", refs=viewer_refs)

                        # Emit used_chunks so frontend can send them back for follow-ups
                        used_chunk_refs = []
                        for c in expert_chunks:
                            used_chunk_refs.append({
                                "source": c["source"],
                                "page": c["page"],
                                "tags": c.get("tags", ""),
                            })
                        yield sse("used_chunks", chunks=used_chunk_refs)

                        yield sse("done")
                        return

                    if action == 'search':
                        search_queries = meta.get('queries', [query])
                        if not search_queries:
                            search_queries = [query + " configuration parameters"]
                        all_queries.extend(search_queries)
                        continue

                # Exhausted all rounds
                print(f"  ⚠️  Exhausted {max_rounds} search rounds, using best available")
                if content:
                    yield sse("content", content=content)
                else:
                    yield sse("content", content="I couldn't find enough relevant information in the documentation. Please try rephrasing your question with more specific technical terms.")
                yield sse("done")

            except GeneratorExit:
                cancel.set()
                print(f"  ⚠️  Client disconnected: {query!r:.50}")
            finally:
                if not is_personal_remote:
                    with queue_lock:
                        if _is_remote:
                            active_requests_remote -= 1
                        else:
                            active_requests_local -= 1
                    sem.release()

        return Response(generate(), mimetype="text/event-stream")

    @app.route("/api/health")
    def health():
        collection = db_state.get('collection')
        try:
            r = requests.get(f"{LLAMA_SERVER_URL}/health", timeout=5)
            llm_status = r.json().get("status", "unknown")
        except Exception:
            llm_status = "offline"
        try:
            r2 = requests.get(f"{LLAMA_FAST_URL}/health", timeout=5)
            fast_status = r2.json().get("status", "unknown")
        except Exception:
            fast_status = "offline" if LLAMA_FAST_URL != LLAMA_SERVER_URL else llm_status
        remote_status = "not_configured"
        if LLM_MODE in ("remote", "both") and REMOTE_LLM_BASE:
            try:
                r3 = requests.get(f"{REMOTE_LLM_BASE}/v1/models", timeout=5)
                remote_status = "ok" if r3.status_code == 200 else "error"
            except Exception:
                remote_status = "offline"
        pdf_count = len([f for f in os.listdir(DOCS_DIR)
                         if f.lower().endswith(SUPPORTED_EXTENSIONS)]) if os.path.isdir(DOCS_DIR) else 0
        return jsonify({
            "status": "ok", "llm_server": llm_status, "llm_fast": fast_status,
            "llm_remote": remote_status, "llm_mode": LLM_MODE,
            "documents_indexed": collection.count() if collection else 0,
            "pdf_files": pdf_count,
            "chunk_index_size": len(db_state.get('chunk_index', {})),
            "active_requests": active_requests_local + active_requests_remote,
            "active_local": active_requests_local, "active_remote": active_requests_remote,
            "queued_requests": queued_requests_local + queued_requests_remote,
            "queued_local": queued_requests_local, "queued_remote": queued_requests_remote,
            "max_parallel": LLM_PARALLEL_SLOTS,
        })

    @app.route("/api/pdf/<path:filename>")
    def serve_pdf(filename):
        safe_name = os.path.basename(filename)
        if not safe_name.lower().endswith('.pdf'):
            return "Not found", 404
        pdf_path = os.path.join(DOCS_DIR, safe_name)
        if not os.path.isfile(pdf_path):
            return "Not found", 404
        return send_from_directory(DOCS_DIR, safe_name, mimetype='application/pdf')

    @app.route("/api/jira/<issue_key>")
    def serve_jira_ticket(issue_key):
        chunk_index = db_state.get('chunk_index', {})
        issue_key = issue_key.upper().strip()
        if not re.match(r'^[A-Z]+-\d+$', issue_key):
            return jsonify({"error": "Invalid issue key"}), 400

        matching_texts = []
        for cid, text in chunk_index.items():
            if f"[{issue_key}]" in text[:200]:
                matching_texts.append((cid, text))

        if not matching_texts:
            return jsonify({"error": "Ticket not found in index", "key": issue_key}), 404

        matching_texts.sort(key=lambda x: x[0])
        full_text = "\n\n".join(t[1] for t in matching_texts)

        title_match = re.search(r'\[' + re.escape(issue_key) + r'\]\s*(.*?)(?:\n|$)', full_text)
        title = title_match.group(1).strip() if title_match else issue_key

        jira_base = CFG.get("jira", {}).get("base_url", "").rstrip("/")
        url = f"{jira_base}/browse/{issue_key}" if jira_base else ""

        return jsonify({
            "key": issue_key, "title": title, "content": full_text,
            "url": url, "chunks": len(matching_texts)
        })

    @app.route("/api/reingest", methods=["POST"])
    def reingest():
        force = request.json.get("force", False) if request.json else False
        if force:
            from ingestion import DOC_MANIFEST_PATH
            try:
                os.remove(DOC_MANIFEST_PATH)
            except FileNotFoundError:
                pass
            try:
                db_state['chroma_client'].delete_collection(COLLECTION_NAME)
            except Exception:
                pass
            init_chroma()
            print("  🔄 Forced full re-ingestion")
        # Use shadow (zero-downtime) for non-forced re-indexing
        count = ingest_documents(shadow=not force)
        return jsonify({"status": "ok", "chunks_ingested": count, "forced": force})

    @app.route("/api/documents")
    def list_documents():
        files = []
        if os.path.isdir(DOCS_DIR):
            for fname in sorted(os.listdir(DOCS_DIR)):
                if fname.lower().endswith(SUPPORTED_EXTENSIONS):
                    fpath = os.path.join(DOCS_DIR, fname)
                    files.append({"name": fname, "size_mb": round(os.path.getsize(fpath) / 1048576, 2)})
        return jsonify({"documents": files})

    @app.route("/api/config")
    def get_config():
        safe_cfg = {k: v for k, v in CFG.items() if k not in ("prompts", "admin", "remote_llm")}
        safe_cfg["llm_mode"] = LLM_MODE
        return jsonify(safe_cfg)

    @app.route("/api/ingest-progress")
    def get_ingest_progress():
        return jsonify({
            "active": ingest_progress['active'],
            "phase": ingest_progress['phase'],
            "current_file": ingest_progress['current_file'],
            "files_done": ingest_progress['files_done'],
            "files_total": ingest_progress['files_total'],
            "chunks_processed": ingest_progress['chunks_processed'],
            "elapsed": round(_time.time() - ingest_progress['started_at'], 1) if ingest_progress['active'] else 0,
            "ready": db_state.get('collection') is not None and (db_state['collection'].count() > 0 if db_state.get('collection') else False),
        })

    # ── User uploads ──────────────────────────────────────────────────────────

    USER_UPLOADS_DIR = os.environ.get("USER_UPLOADS_DIR", "/data/user_uploads")

    def _get_user_collection(user_id):
        """Get or create a per-user ChromaDB collection (isolated from shared)."""
        client = db_state.get('chroma_client')
        if not client:
            return None
        safe_name = "user_" + re.sub(r'[^a-zA-Z0-9_]', '_', user_id)[:48]
        try:
            return client.get_or_create_collection(
                name=safe_name, metadata={"hnsw:space": "cosine"})
        except Exception as e:
            print(f"  ⚠️  Failed to get user collection {safe_name}: {e}")
            return None

    @app.route("/api/upload", methods=["POST"])
    def user_upload():
        user_id = _safe_user_id(request.cookies.get("chatbot_user_id", ""))
        if not user_id:
            user_id = str(uuid.uuid4())
        file = request.files.get("file")
        if not file or not file.filename:
            return jsonify({"error": "No file provided"}), 400
        fname = secure_filename(file.filename)
        if not fname.lower().endswith(SUPPORTED_EXTENSIONS):
            return jsonify({"error": f"Unsupported format. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"}), 400
        user_dir = os.path.join(USER_UPLOADS_DIR, user_id)
        os.makedirs(user_dir, exist_ok=True)
        fpath = os.path.join(user_dir, fname)
        file.save(fpath)

        # Chunk and index into the user's PRIVATE ChromaDB collection
        chunks_added = 0
        try:
            user_col = _get_user_collection(user_id)
            if user_col:
                pages = _extract_file(fpath, fname)
                if pages:
                    sample_chunks = [p["text"] for p in pages if p.get("text")]
                    doc_tags = auto_tag_document(fname, sample_chunks)
                    tags_str = ",".join(doc_tags)
                    doc_chunks = []
                    for page_data in pages:
                        if page_data.get("_content_type") == "jira":
                            doc_chunks.extend(jira_chunk(
                                page_data["text"], source=fname, page=page_data["page"]))
                        else:
                            doc_chunks.extend(smart_chunk(
                                page_data["text"], source=fname, page=page_data["page"]))
                    if doc_chunks:
                        batch_size = 500
                        for bi in range(0, len(doc_chunks), batch_size):
                            batch = doc_chunks[bi:bi + batch_size]
                            user_col.add(
                                ids=[c["id"] for c in batch],
                                documents=[c["text"] for c in batch],
                                metadatas=[{"source": c["source"], "page": c["page"],
                                            "chunk_index": c["chunk_index"],
                                            "tags": tags_str,
                                            "user_id": user_id} for c in batch])
                        chunks_added = len(doc_chunks)
                        print(f"  📤 User upload indexed: {fname} → {chunks_added} chunks (user={user_id[:8]})")
        except Exception as e:
            print(f"  ⚠️  User upload indexing failed: {e}")

        resp = jsonify({"status": "ok", "filename": fname, "chunks": chunks_added})
        resp.set_cookie("chatbot_user_id", user_id, max_age=365*86400, samesite="Lax")
        return resp

    @app.route("/api/user/files")
    def user_files():
        user_id = _safe_user_id(request.cookies.get("chatbot_user_id", ""))
        if not user_id:
            return jsonify({"files": []})
        user_dir = os.path.join(USER_UPLOADS_DIR, user_id)
        if not os.path.isdir(user_dir):
            return jsonify({"files": []})
        files = []
        for f in sorted(os.listdir(user_dir)):
            fp = os.path.join(user_dir, f)
            files.append({"name": f, "size_mb": round(os.path.getsize(fp) / 1048576, 2)})
        return jsonify({"files": files})

    @app.route("/api/user/files/<filename>", methods=["DELETE"])
    def user_delete_file(filename):
        user_id = _safe_user_id(request.cookies.get("chatbot_user_id", ""))
        if not user_id:
            return jsonify({"error": "No user ID"}), 400
        safe_name = secure_filename(filename)
        fpath = os.path.join(USER_UPLOADS_DIR, user_id, safe_name)
        if os.path.isfile(fpath):
            os.remove(fpath)
            # Remove chunks from user's private ChromaDB collection
            try:
                user_col = _get_user_collection(user_id)
                if user_col:
                    existing = user_col.get(where={"source": safe_name})
                    if existing["ids"]:
                        user_col.delete(ids=existing["ids"])
                        print(f"  🗑️  Removed {len(existing['ids'])} user chunks: {safe_name}")
            except Exception as e:
                print(f"  ⚠️  Error removing user upload chunks: {e}")
            return jsonify({"status": "ok"})
        return jsonify({"error": "File not found"}), 404

    @app.route("/api/user/delete-data", methods=["POST"])
    def user_delete_all():
        user_id = _safe_user_id(request.cookies.get("chatbot_user_id", ""))
        if not user_id:
            return jsonify({"status": "ok", "message": "Nothing to delete"})
        user_dir = os.path.join(USER_UPLOADS_DIR, user_id)
        if os.path.isdir(user_dir):
            shutil.rmtree(user_dir)
        # Drop the user's entire ChromaDB collection
        try:
            client = db_state.get('chroma_client')
            if client:
                safe_name = "user_" + re.sub(r'[^a-zA-Z0-9_]', '_', user_id)[:48]
                try:
                    client.delete_collection(name=safe_name)
                    print(f"  🗑️  Dropped user collection: {safe_name}")
                except Exception:
                    pass  # Collection may not exist
        except Exception as e:
            print(f"  ⚠️  Error dropping user collection: {e}")
        return jsonify({"status": "ok"})

    # ── User file serving ─────────────────────────────────────────────────────

    MIME_MAP = {
        '.pdf': 'application/pdf', '.txt': 'text/plain', '.log': 'text/plain',
        '.md': 'text/markdown', '.csv': 'text/csv', '.tsv': 'text/tab-separated-values',
        '.html': 'text/html', '.htm': 'text/html', '.json': 'application/json',
        '.xml': 'application/xml', '.rst': 'text/plain',
        '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
        '.gif': 'image/gif', '.bmp': 'image/bmp', '.tiff': 'image/tiff',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.xlsx': 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
    }

    @app.route("/api/user/serve/<path:filename>")
    def serve_user_file(filename):
        """Serve a file from the user's personal upload directory."""
        user_id = _safe_user_id(request.cookies.get("chatbot_user_id", ""))
        if not user_id:
            return "Unauthorized", 401
        safe_name = secure_filename(os.path.basename(filename))
        user_dir = os.path.join(USER_UPLOADS_DIR, user_id)
        fpath = os.path.join(user_dir, safe_name)
        if not os.path.isfile(fpath):
            return "Not found", 404
        ext = os.path.splitext(safe_name)[1].lower()
        mime = MIME_MAP.get(ext, 'application/octet-stream')
        return send_from_directory(user_dir, safe_name, mimetype=mime)

    # ── Admin endpoints ───────────────────────────────────────────────────────

    @app.route("/api/admin/login", methods=["POST"])
    def admin_login():
        data = request.json or {}
        password = data.get("password", "")
        admin_cfg = CFG.get("admin", {})
        if password == admin_cfg.get("password", ""):
            return jsonify({"status": "ok", "token": hashlib.sha256(password.encode()).hexdigest()})
        return jsonify({"error": "Invalid password"}), 401

    def _check_admin():
        token = (request.headers.get("X-Admin-Token") or "").strip()
        admin_cfg = CFG.get("admin", {})
        expected = hashlib.sha256(admin_cfg.get("password", "").encode()).hexdigest()
        return token == expected

    @app.route("/api/admin/upload", methods=["POST"])
    def admin_upload():
        if not _check_admin():
            return jsonify({"error": "Unauthorized"}), 401
        file = request.files.get("file")
        if not file or not file.filename:
            return jsonify({"error": "No file provided"}), 400
        fname = secure_filename(file.filename)
        if not fname.lower().endswith(SUPPORTED_EXTENSIONS):
            return jsonify({"error": f"Unsupported format. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"}), 400
        fpath = os.path.join(DOCS_DIR, fname)
        # Check for duplicates by hash
        if os.path.isfile(fpath):
            with open(fpath, "rb") as f:
                existing_hash = hashlib.sha256(f.read()).hexdigest()[:16]
            file_data = file.read()
            new_hash = hashlib.sha256(file_data).hexdigest()[:16]
            if existing_hash == new_hash:
                return jsonify({"status": "duplicate", "message": f"{fname} already exists with same content"})
            file.seek(0)
        file.save(fpath)
        # Trigger background re-index
        threading.Thread(target=lambda: ingest_documents(shadow=True), daemon=True).start()
        return jsonify({"status": "ok", "filename": fname, "message": "File uploaded. Re-indexing in background..."})

    @app.route("/api/admin/documents/<filename>", methods=["DELETE"])
    def admin_delete_doc(filename):
        if not _check_admin():
            return jsonify({"error": "Unauthorized"}), 401
        fname = secure_filename(filename)
        fpath = os.path.join(DOCS_DIR, fname)
        if not os.path.isfile(fpath):
            return jsonify({"error": "File not found"}), 404
        os.remove(fpath)
        # Trigger background re-index
        threading.Thread(target=lambda: ingest_documents(shadow=True), daemon=True).start()
        return jsonify({"status": "ok", "message": f"{fname} deleted. Re-indexing in background..."})

    # ── Admin tag editor ──────────────────────────────────────────────────────

    @app.route("/api/admin/tags")
    def admin_get_tags():
        """Get all document tags for the admin editor."""
        if not _check_admin():
            return jsonify({"error": "Unauthorized"}), 401
        doc_tags = db_state.get('doc_tags', {})
        available_tags = CFG.get("document_tags", [])
        result = []
        for fname, tags in sorted(doc_tags.items()):
            result.append({"filename": fname, "tags": tags if isinstance(tags, list) else list(tags)})
        return jsonify({"documents": result, "available_tags": available_tags})

    @app.route("/api/admin/tags/<path:filename>", methods=["PUT"])
    def admin_update_tags(filename):
        """Update tags for a specific document."""
        if not _check_admin():
            return jsonify({"error": "Unauthorized"}), 401
        data = request.json or {}
        new_tags = data.get("tags", [])
        if not new_tags or not isinstance(new_tags, list):
            return jsonify({"error": "Provide a list of tags"}), 400
        available_tags = CFG.get("document_tags", [])
        new_tags = [t for t in new_tags if t in available_tags]
        if not new_tags:
            return jsonify({"error": "No valid tags provided"}), 400

        # Update doc_tags state
        doc_tags = db_state.get('doc_tags', {})
        doc_tags[filename] = new_tags
        db_state['doc_tags'] = doc_tags

        # Update manifest on disk
        manifest_path = os.environ.get("MANIFEST_PATH", "/data/doc_manifest.json")
        try:
            if os.path.isfile(manifest_path):
                with open(manifest_path, 'r') as f:
                    manifest = json.load(f)
                if filename in manifest:
                    if isinstance(manifest[filename], dict):
                        manifest[filename]["tags"] = new_tags
                    else:
                        manifest[filename] = {"hash": manifest[filename], "tags": new_tags}
                    with open(manifest_path, 'w') as f:
                        json.dump(manifest, f, indent=2)
        except Exception as e:
            print(f"  ⚠️  Manifest update failed: {e}")

        # Update tags in ChromaDB metadata for all chunks of this document
        tags_str = ",".join(new_tags)
        updated = 0
        try:
            collection = db_state.get('collection')
            if collection:
                existing = collection.get(where={"source": filename})
                if existing["ids"]:
                    for meta in existing["metadatas"]:
                        meta["tags"] = tags_str
                    batch_size = 5000
                    ids = existing["ids"]
                    metas = existing["metadatas"]
                    for i in range(0, len(ids), batch_size):
                        collection.update(ids=ids[i:i+batch_size], metadatas=metas[i:i+batch_size])
                    updated = len(ids)
                    _rebuild_bm25_from_collection()
        except Exception as e:
            print(f"  ⚠️  ChromaDB tag update failed: {e}")

        return jsonify({"status": "ok", "filename": filename, "tags": new_tags, "chunks_updated": updated})

    @app.route("/api/admin/retag-all", methods=["POST"])
    def admin_retag_all():
        """Re-tag all documents using the LLM (forces 3 tags each)."""
        if not _check_admin():
            return jsonify({"error": "Unauthorized"}), 401
        collection = db_state.get('collection')
        if not collection:
            return jsonify({"error": "No collection loaded"}), 500
        doc_tags = db_state.get('doc_tags', {})
        results = {}
        for fname in sorted(doc_tags.keys()):
            try:
                # Get sample chunks for this document
                existing = collection.get(where={"source": fname}, limit=20)
                sample_chunks = existing.get("documents", []) if existing else []
                new_tags = auto_tag_document(fname, sample_chunks)
                # Update in-memory state
                doc_tags[fname] = new_tags
                # Update ChromaDB metadata in batches
                tags_str = ",".join(new_tags)
                all_doc = collection.get(where={"source": fname})
                if all_doc["ids"]:
                    batch_size = 5000
                    ids = all_doc["ids"]
                    metas = all_doc["metadatas"]
                    for meta in metas:
                        meta["tags"] = tags_str
                    for i in range(0, len(ids), batch_size):
                        collection.update(
                            ids=ids[i:i+batch_size],
                            metadatas=metas[i:i+batch_size]
                        )
                results[fname] = new_tags
            except Exception as e:
                results[fname] = f"error: {e}"
        db_state['doc_tags'] = doc_tags
        # Save to manifest
        manifest_path = os.environ.get("MANIFEST_PATH", "/data/doc_manifest.json")
        try:
            if os.path.isfile(manifest_path):
                with open(manifest_path, 'r') as f:
                    manifest = json.load(f)
                for fname, tags in doc_tags.items():
                    if fname in manifest and isinstance(manifest[fname], dict):
                        manifest[fname]["tags"] = tags
                with open(manifest_path, 'w') as f:
                    json.dump(manifest, f, indent=2)
        except Exception as e:
            print(f"  ⚠️  Manifest save failed: {e}")
        _rebuild_bm25_from_collection()
        return jsonify({"status": "ok", "results": results})

    # ── GitHub Copilot device code auth flow ──────────────────────────────────

    GITHUB_BASE_URL = "https://github.com"
    GITHUB_API_BASE_URL = "https://api.github.com"
    GITHUB_CLIENT_ID = "Iv1.b507a08c87ecfe98"
    GITHUB_APP_SCOPES = "read:user"
    COPILOT_HEADERS_BASE = {
        "editor-version": "vscode/1.100.0",
        "editor-plugin-version": "copilot-chat/0.26.7",
        "user-agent": "GitHubCopilotChat/0.26.7",
        "x-github-api-version": "2025-04-01",
    }

    @app.route("/api/copilot/device-code", methods=["POST"])
    def copilot_device_code():
        """Start GitHub device code auth flow for Copilot."""
        try:
            resp = requests.post(
                f"{GITHUB_BASE_URL}/login/device/code",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                json={"client_id": GITHUB_CLIENT_ID, "scope": GITHUB_APP_SCOPES},
                timeout=15)
            if resp.status_code != 200:
                return jsonify({"error": f"GitHub returned {resp.status_code}"}), 502
            data = resp.json()
            return jsonify({
                "device_code": data["device_code"],
                "user_code": data["user_code"],
                "verification_uri": data["verification_uri"],
                "expires_in": data["expires_in"],
                "interval": data["interval"],
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/copilot/poll-token", methods=["POST"])
    def copilot_poll_token():
        """Poll for GitHub access token after user enters device code."""
        data = request.json or {}
        device_code = data.get("device_code", "")
        if not device_code:
            return jsonify({"error": "device_code required"}), 400
        try:
            resp = requests.post(
                f"{GITHUB_BASE_URL}/login/oauth/access_token",
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                json={
                    "client_id": GITHUB_CLIENT_ID,
                    "device_code": device_code,
                    "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                },
                timeout=15)
            gh_data = resp.json()
            print(f"  🐙 Copilot poll: status={resp.status_code} keys={list(gh_data.keys())}")

            # GitHub returns 200 with error field for pending/slow_down/expired
            if gh_data.get("error"):
                err = gh_data["error"]
                if err in ("authorization_pending", "slow_down"):
                    return jsonify({"status": "pending", "error_code": err})
                # expired_token, unsupported_grant_type, etc.
                return jsonify({"status": "error", "error": gh_data.get("error_description", err)})

            access_token = gh_data.get("access_token")
            if not access_token:
                return jsonify({"status": "pending"})

            print(f"  🐙 Got GitHub token: {access_token[:8]}...")

            # Exchange GitHub token for Copilot token
            try:
                copilot_resp = requests.get(
                    f"{GITHUB_API_BASE_URL}/copilot_internal/v2/token",
                    headers={
                        "Authorization": f"token {access_token}",
                        "Accept": "application/json",
                        **COPILOT_HEADERS_BASE,
                    },
                    timeout=15)
                print(f"  🐙 Copilot token exchange: status={copilot_resp.status_code}")
                if copilot_resp.status_code == 200:
                    copilot_data = copilot_resp.json()
                    return jsonify({
                        "status": "ok",
                        "github_token": access_token,
                        "copilot_token": copilot_data.get("token", ""),
                        "expires_at": copilot_data.get("expires_at", 0),
                        "refresh_in": copilot_data.get("refresh_in", 0),
                    })
                else:
                    err_text = copilot_resp.text[:200]
                    print(f"  ⚠️  Copilot token exchange failed: {err_text}")
                    return jsonify({
                        "status": "github_ok",
                        "github_token": access_token,
                        "error": f"GitHub connected but Copilot token failed ({copilot_resp.status_code}). "
                                 "Make sure your GitHub account has Copilot access.",
                    })
            except Exception as e:
                print(f"  ⚠️  Copilot token exchange error: {e}")
                return jsonify({
                    "status": "github_ok",
                    "github_token": access_token,
                    "error": f"GitHub connected but Copilot exchange failed: {e}",
                })

        except Exception as e:
            print(f"  ⚠️  Copilot poll error: {e}")
            return jsonify({"error": str(e)}), 500

    @app.route("/api/copilot/refresh-token", methods=["POST"])
    def copilot_refresh_token():
        """Refresh Copilot token using stored GitHub token."""
        data = request.json or {}
        github_token = data.get("github_token", "")
        if not github_token:
            return jsonify({"error": "github_token required"}), 400
        try:
            resp = requests.get(
                f"{GITHUB_API_BASE_URL}/copilot_internal/v2/token",
                headers={
                    "Authorization": f"token {github_token}",
                    "Accept": "application/json",
                    **COPILOT_HEADERS_BASE,
                },
                timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                return jsonify({
                    "copilot_token": data.get("token", ""),
                    "expires_at": data.get("expires_at", 0),
                    "refresh_in": data.get("refresh_in", 0),
                })
            return jsonify({"error": f"GitHub returned {resp.status_code}"}), 502
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/copilot/models", methods=["POST"])
    def copilot_models():
        """List available Copilot models."""
        data = request.json or {}
        copilot_token = data.get("copilot_token", "")
        if not copilot_token:
            return jsonify({"error": "copilot_token required"}), 400
        try:
            resp = requests.get(
                "https://api.githubcopilot.com/models",
                headers={
                    "Authorization": f"Bearer {copilot_token}",
                    "Accept": "application/json",
                    "copilot-integration-id": "vscode-chat",
                    **COPILOT_HEADERS_BASE,
                },
                timeout=15)
            if resp.status_code == 200:
                models_data = resp.json()
                models = []
                for m in models_data.get("data", []):
                    caps = m.get("capabilities", {})
                    models.append({
                        "id": m.get("id", ""),
                        "name": m.get("name", m.get("id", "")),
                        "vendor": m.get("vendor", ""),
                        "version": m.get("version", ""),
                        "preview": m.get("preview", False),
                        "type": caps.get("type", ""),
                        "family": caps.get("family", ""),
                        "max_output_tokens": caps.get("limits", {}).get("max_output_tokens", 0),
                    })
                return jsonify({"models": models})
            return jsonify({"error": f"Copilot returned {resp.status_code}"}), 502
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @app.route("/api/copilot/validate", methods=["POST"])
    def copilot_validate():
        """Validate a stored Copilot token (github_token). Refreshes if needed."""
        data = request.json or {}
        github_token = data.get("github_token", "")
        if not github_token:
            return jsonify({"valid": False, "error": "No github_token"}), 400
        try:
            resp = requests.get(
                f"{GITHUB_API_BASE_URL}/copilot_internal/v2/token",
                headers={
                    "Authorization": f"token {github_token}",
                    "Accept": "application/json",
                    **COPILOT_HEADERS_BASE,
                },
                timeout=15)
            if resp.status_code == 200:
                copilot_data = resp.json()
                return jsonify({
                    "valid": True,
                    "copilot_token": copilot_data.get("token", ""),
                    "expires_at": copilot_data.get("expires_at", 0),
                })
            return jsonify({"valid": False, "error": f"Token invalid ({resp.status_code})"})
        except Exception as e:
            return jsonify({"valid": False, "error": str(e)})
