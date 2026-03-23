"""Orchestrator module – the 0.8B model decides search, scoring, evaluation,
and expert-message construction for the LocoRag RAG pipeline."""

import re

from config_mgr import CFG
from llm import query_llm_blocking, estimate_tokens
from retrieval import retrieve, deep_expand_chunk, expand_chunk, issue_key_retrieve
from ingestion import state


# ── Router — LLM decides whether to answer directly or search docs ─────────

import re as _re

# Simple greeting patterns that should never trigger a doc search
_GREETING_RE = _re.compile(
    r'^(hi|hello|hey|bonjour|salut|coucou|thanks|thank you|merci|bye|goodbye'
    r'|good morning|good evening|bonsoir|good night|what\'?s up|sup)[\s!?.,:;]*$',
    _re.IGNORECASE
)
_CONVERSATIONAL_RE = _re.compile(
    r'^(what did (i|my|we) (say|ask|write)|remember|recall|do you remember'
    r'|what was my (last|previous)|repeat)',
    _re.IGNORECASE
)


def match_document(query: str) -> dict | None:
    """Use the fast LLM to match a document-request query to the best document.

    Returns {'filename': str, 'nice_name': str} or None if no match.
    """
    doc_list = state.get('document_list_cache', [])
    if not doc_list:
        return None

    doc_name_to_filename = state.get('doc_name_to_filename', {})
    descriptions = state.get('doc_descriptions', {})

    doc_entries = []
    for i, name in enumerate(doc_list):
        entry = f"{i + 1}. {name}"
        desc = descriptions.get(name, '')
        if desc:
            entry += f" — {desc}"
        doc_entries.append(entry)
    doc_list_str = "\n".join(doc_entries)

    prompt = (
        "The user wants to view a specific document. Match their request to the BEST document from this list.\n\n"
        f"DOCUMENTS:\n{doc_list_str}\n\n"
        "Reply with ONLY the number of the best matching document, or 0 if none match.\n"
        "NUMBER:"
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": query}
    ]
    raw = query_llm_blocking(messages, max_tokens=10, use_fast=True)
    if not raw:
        return None

    match = re.search(r'(\d+)', raw.strip())
    if not match:
        return None
    idx = int(match.group(1)) - 1
    if idx < 0 or idx >= len(doc_list):
        return None

    nice_name = doc_list[idx]
    filename = doc_name_to_filename.get(nice_name, '')
    if not filename:
        return None
    return {'filename': filename, 'nice_name': nice_name}


def router_decide(query: str, history: list[dict],
                  classification: dict) -> dict:
    """Classification-based router: uses TYPE from classify_and_translate to decide.

    greeting/conversational → ANSWER (fast model generates reply)
    document_request       → DOCUMENT (match + open document in sidebar)
    technical/issue/general → SEARCH (search docs pipeline)

    Includes pattern-based fallback for greetings that small LLMs misclassify.

    Returns dict:
        decision: 'answer' | 'search' | 'document'
        response: direct answer text (only when decision == 'answer')
        matched_doc: filename (only when decision == 'document')
        matched_name: nice name (only when decision == 'document')
    """
    qtype = classification.get('query_type', 'general')

    # Pattern-based fallback: catch greetings even if LLM misclassified
    stripped = query.strip()
    if _GREETING_RE.match(stripped):
        qtype = 'greeting'
    elif _CONVERSATIONAL_RE.match(stripped):
        qtype = 'conversational'

    # document_request → match document and open in sidebar
    if qtype == 'document_request':
        matched = match_document(query)
        if matched:
            return {"decision": "document",
                    "matched_doc": matched['filename'],
                    "matched_name": matched['nice_name'],
                    "response": ""}
        # Fall back to search if no match found
        return {"decision": "search", "response": ""}

    # greeting/conversational → answer directly without searching
    if qtype in ('greeting', 'conversational'):
        doc_list = state['document_list_cache']
        doc_list_str = ", ".join(doc_list[:10]) if doc_list else "(none)"
        app_name = CFG.get("branding", {}).get("app_name", "Documentation Assistant")

        answer_prompt = (
            f"You are the {app_name} chatbot. "
            f"Available docs: {doc_list_str}. "
            "Answer the user based on conversation history. Be brief and helpful."
        )
        messages = [{"role": "system", "content": answer_prompt}]
        for msg in history[-6:]:
            messages.append(msg)
        messages.append({"role": "user", "content": query})

        answer = query_llm_blocking(messages,
                                    max_tokens=CFG["pipeline"].get("router_max_tokens", 300),
                                    use_fast=True)

        return {"decision": "answer", "response": answer or "Hello! How can I help?"}

    # technical/issue/general → always search docs
    return {"decision": "search", "response": ""}


# ── Query normalization ────────────────────────────────────────────────────────

# Build issue key regex from config (e.g., configured issue key patterns → r'\b(proj|ops)\s*[-_]?\s*(\d+)\b')
_issue_key_patterns = CFG.get("issue_key_patterns", [])
if _issue_key_patterns:
    _issue_alt = "|".join(re.escape(p) for p in _issue_key_patterns)
    ISSUE_NORMALIZE_RE = re.compile(
        rf'\b({_issue_alt})\s*[-_]?\s*(\d+)\b', re.IGNORECASE)
else:
    ISSUE_NORMALIZE_RE = None


def normalize_query(query: str) -> str:
    """Normalize issue key patterns: 'proj 123' → 'PROJ-123'."""
    if ISSUE_NORMALIZE_RE is None:
        return query
    return ISSUE_NORMALIZE_RE.sub(
        lambda m: f"{m.group(1).upper()}-{m.group(2)}", query)


def extract_technical_terms(query: str) -> list[str]:
    """Extract likely technical terms (CamelCase, ALLCAPS, issue keys) from a query."""
    stopwords = {'comment', 'how', 'what', 'where', 'when', 'which', 'would', 'could',
                 'should', 'please', 'about', 'their', 'there', 'these', 'those',
                 'enable', 'disable', 'before', 'after', 'hello', 'bonjour'}
    terms = []
    words = re.findall(r'\b\w+\b', query)
    for w in words:
        if len(w) < 3 or w.lower() in stopwords:
            continue
        has_upper = any(c.isupper() for c in w)
        has_lower = any(c.islower() for c in w)
        # CamelCase / mixedCase technical terms (e.g. SetPower, WlanConfig)
        if has_upper and has_lower and len(w) > 5:
            terms.append(w)
        # ALL CAPS terms 3+ chars (e.g. WLAN, APN, HTTP, REST)
        elif w.isupper() and len(w) >= 3:
            terms.append(w)
    return terms


def _extract_queries(raw: str) -> list[str]:
    """Extract search query strings from raw text (numbered, bulleted, or quoted)."""
    queries = []
    for line in raw.strip().split('\n'):
        line = line.strip().strip('-•*').strip()
        line = re.sub(r'^\d+[\.\)]\s*', '', line).strip()
        line = line.strip('"').strip("'")
        if len(line) > 3:
            queries.append(line)
    return queries[:5]


# ── Response parsing ───────────────────────────────────────────────────────────

_MARKER_RE = re.compile(
    r'\[/?SEARCH\]|\[DONE\]|\[ESCALATE\]|\[REASON\]|\[EXPAND[:\s]*[\d,\s]*\]|\[BEST[:\s]*[\d,\s]*\]|\[CONTEXT:\w+\]|\[KEYWORDS:[^\]]*\]')


def _strip_markers(text: str) -> str:
    """Remove all action markers from displayed content."""
    return _MARKER_RE.sub('', text).strip()


def parse_orchestrator_response(text: str) -> tuple:
    """Parse orchestrator output for action markers.

    Returns (action, content, metadata) where action is:
      'search'   — queries in metadata['queries'], keywords in metadata['keywords']
      'expand'   — excerpt indices to deep-expand in metadata['expand_indices']
      'escalate' — draft in content, best chunk indices in metadata['best_chunks']
      'done'     — final answer in content
    """
    # Extract [KEYWORDS:...] if present (used for targeted keyword recall)
    kw_match = re.search(r'\[KEYWORDS:\s*([^\]]+)\]', text)
    extracted_keywords = []
    if kw_match:
        extracted_keywords = [k.strip() for k in kw_match.group(1).split(',') if k.strip()]

    # [SEARCH]...[/SEARCH] — both tags present
    search_match = re.search(r'\[SEARCH\](.*?)\[/SEARCH\]', text, re.DOTALL)
    if search_match:
        queries = _extract_queries(search_match.group(1))
        if queries:
            # Preserve any draft text before the [SEARCH] tag
            draft = text[:text.index('[SEARCH]')].strip()
            draft = _strip_markers(draft)
            return ('search', draft, {'queries': queries, 'keywords': extracted_keywords})

    # Fallback: [/SEARCH] without opening [SEARCH] (small models forget it)
    if '[/SEARCH]' in text:
        before_close = text[:text.index('[/SEARCH]')]
        # Check for draft before the queries section
        draft_end = before_close
        quoted = re.findall(r'"([^"]{4,})"', before_close)
        if quoted:
            return ('search', _strip_markers(draft_end), {'queries': quoted[:5]})
        queries = _extract_queries(before_close)
        if queries:
            return ('search', '', {'queries': queries})

    # Fallback: lone [SEARCH] without [/SEARCH] — extract queries from text after it
    if '[SEARCH]' in text:
        after_search = text[text.index('[SEARCH]') + len('[SEARCH]'):]
        queries = _extract_queries(after_search)
        if queries:
            draft = text[:text.index('[SEARCH]')].strip()
            draft = _strip_markers(draft)
            return ('search', draft, {'queries': queries})

    # [EXPAND:2,5] — request deeper context on specific excerpts
    expand_match = re.search(r'\[EXPAND[:\s]*([\d,\s]+)\]', text)
    if expand_match:
        expand_indices = [int(n.strip()) for n in expand_match.group(1).split(',')
                         if n.strip().isdigit()]
        if expand_indices:
            return ('expand', '', {'expand_indices': expand_indices})

    # [ESCALATE]
    if '[ESCALATE]' in text:
        draft = text.split('[ESCALATE]')[0].strip()
        best_match = re.search(r'\[BEST[:\s]*([\d,\s]+)\]', draft)
        best_chunks = []
        if best_match:
            best_chunks = [int(n.strip()) for n in best_match.group(1).split(',')
                          if n.strip().isdigit()]
        # Extract context mode if present
        context_match = re.search(r'\[CONTEXT:(\w+)\]', text)
        context_mode = context_match.group(1).lower() if context_match else "auto"
        if context_mode not in ("comprehensive", "focused", "diverse"):
            context_mode = "auto"
        draft = _strip_markers(draft)
        return ('escalate', draft, {'best_chunks': best_chunks, 'context_mode': context_mode})

    # [DONE] or direct answer — strip all leftover markers
    content = _strip_markers(text)
    return ('done', content, {})


# ── Classification & translation ──────────────────────────────────────────────

def classify_and_translate(query: str, history: list[dict] = None,
                           previous_chunk_sources: list[str] = None) -> dict:
    """0.8B pre-search step: detect language, translate, classify query type.

    Returns dict with:
        - english_query: translated query (or original if already English)
        - original_query: the original query as-is
        - query_type: 'technical' | 'issue' | 'general'
        - extra_keywords: list of additional search terms
    """
    # Build context hint from recent history for follow-up resolution
    context_hint = ""
    if history and len(history) >= 2:
        for msg in reversed(history[-4:]):
            if msg.get("role") == "assistant" and msg.get("content"):
                ctx = msg["content"][:500]
                context_hint = (
                    f"\nCONVERSATION CONTEXT (previous answer, for resolving follow-up references):\n"
                    f"{ctx}\n"
                )
                break

    # Add previous chunk source names for better follow-up context
    if previous_chunk_sources:
        unique_sources = list(dict.fromkeys(previous_chunk_sources))[:8]
        sources_str = ", ".join(s.replace("_", " ") for s in unique_sources)
        context_hint += f"\nPREVIOUS DOCUMENTS USED: {sources_str}\n"

    prompt = (
        "Classify this query. Reply with exactly:\n"
        "LANG: <language>\n"
        "EN: <english translation>\n"
        "TYPE: <greeting|technical|issue|general|conversational|document_request>\n"
        "KEYWORDS: <2-3 extra search terms>\n\n"
        "Use document_request when the user asks to SEE, OPEN, SHOW, or DISPLAY a specific document "
        "(e.g. 'show me the test commands document', 'open the API spec', 'can I see the project issues file'). "
        "Do NOT use document_request if they ask a QUESTION about document content "
        "(e.g. 'what does the test commands document say about wifi?' → technical).\n"
    )
    if context_hint:
        prompt = context_hint + "\n" + prompt
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": query}
    ]
    raw = query_llm_blocking(messages, max_tokens=CFG["pipeline"].get("classify_max_tokens", 120), use_fast=True)

    result = {
        'english_query': query,
        'original_query': query,
        'query_type': 'general',
        'extra_keywords': [],
    }
    if not raw:
        return result

    for line in raw.strip().split('\n'):
        line = line.strip()
        if line.upper().startswith('LANG:'):
            lang = line.split(':', 1)[1].strip().lower()
            result['language'] = lang
        elif line.upper().startswith('EN:'):
            en = line.split(':', 1)[1].strip()
            if en and len(en) > 3:
                result['english_query'] = en
        elif line.upper().startswith('TYPE:'):
            qtype = line.split(':', 1)[1].strip().lower()
            if qtype in ('greeting', 'technical', 'issue', 'general', 'conversational', 'document_request'):
                result['query_type'] = qtype
        elif line.upper().startswith('KEYWORDS:') or line.upper().startswith('KEYWORD:'):
            kws = line.split(':', 1)[1].strip()
            result['extra_keywords'] = [k.strip() for k in kws.split(',') if k.strip()]

    return result


# ── Multi-query retrieval ─────────────────────────────────────────────────────

def multi_query_retrieve(queries: list[str], top_k: int,
                         source_filter: list[str] = None,
                         use_hyde: bool = True) -> list[dict]:
    """Search with multiple queries and merge results.

    source_filter: optional list of source filenames to restrict search to.
    use_hyde: whether to use HyDE + cross-encoder (default True). Set False for supplementary calls.
    Retrieves a large pool (3x top_k) to ensure diverse sources are represented.
    """
    all_results = {}
    pool_k = top_k * 3

    # First: exact issue key lookup across all queries (unfiltered)
    if not source_filter:
        full_query = " ".join(queries)
        exact_hits = issue_key_retrieve(full_query, top_k=top_k)
        for d in exact_hits:
            key = (d["source"], d["page"], d["text"][:80])
            all_results[key] = d

    # Then: semantic + BM25 retrieval for each query
    # Only use HyDE for the first query to avoid excessive LLM calls
    for i, q in enumerate(queries):
        docs = retrieve(q, top_k=pool_k,
                        source_filter=source_filter,
                        use_hyde=(use_hyde and i == 0))
        for d in docs:
            key = (d["source"], d["page"], d["text"][:80])
            if key not in all_results or d["distance"] < all_results[key]["distance"]:
                all_results[key] = d

    # Sort by distance (best first)
    sorted_results = sorted(all_results.values(), key=lambda d: d["distance"])

    # Per-document cap: limit chunks per source to prevent one doc from dominating
    max_per_src = max(2, top_k // 5)

    capped = []
    source_count = {}
    for d in sorted_results:
        src = d["source"]
        source_count[src] = source_count.get(src, 0) + 1
        if source_count[src] <= max_per_src:
            capped.append(d)
        if len(capped) >= top_k:
            break
    return capped[:top_k]


# ── Orchestrator LLM calls ────────────────────────────────────────────────────

def orchestrator_target_documents(query: str, classification: dict) -> dict:
    """Identify the most relevant documents for a query before searching.

    Returns dict with:
        target_docs: list of source filenames to focus on (2-4 docs)
        queries: list of targeted search queries
        reasoning: brief explanation of why these docs were chosen
    """
    doc_list = state.get('document_list_cache', [])
    if not doc_list:
        return {'target_docs': [], 'queries': [query], 'reasoning': ''}

    # Build numbered doc list with descriptions
    doc_descriptions = state.get('document_descriptions', {})
    numbered = []
    for i, name in enumerate(doc_list, 1):
        desc = doc_descriptions.get(name, '')
        desc_str = f" — {desc}" if desc else ""
        numbered.append(f"  {i}. {name}{desc_str}")
    doc_list_str = "\n".join(numbered)

    extra_kws = classification.get('extra_keywords', [])
    kw_hint = f"\nExtra keywords from classification: {', '.join(extra_kws)}" if extra_kws else ""

    prompt = (
        "You are a document research strategist for a technical documentation system.\n\n"
        f"Available documents:\n{doc_list_str}\n"
        f"{kw_hint}\n\n"
        "Given the user's question, identify which 2-6 documents are MOST LIKELY to contain the answer.\n"
        "Read each document name and key terms carefully — they tell you what each document contains.\n"
        "Then generate 3-5 targeted search queries using exact technical terms.\n\n"
        "GUIDELINES:\n"
        "- Pick documents whose name/description MATCHES the user's topic.\n"
        "- If the user asks for commands or examples, include test result or command reference documents.\n"
        "- If the user asks about parameter VALUES or configuration SETTINGS, include 'Test', 'Command', or 'Results' documents — they contain actual configuration dumps with real values.\n"
        "- If the user asks about configuration, include specification documents.\n"
        "- If the user asks about bugs or issues, include issue tracker documents.\n"
        "- For broad questions spanning multiple areas, include more documents (up to 6).\n"
        "- Do NOT default to the first few documents — read the names carefully.\n\n"
        "Reply in this EXACT format:\n"
        "DOCS: <comma-separated document numbers from the list above>\n"
        "REASON: <one line explaining why>\n"
        "[SEARCH]\n"
        "<first query: rephrase the user question with exact technical terms>\n"
        "<second query: target a specific interface, parameter name, or config file>\n"
        "<third query: use alternative terms or target a different document section>\n"
        "[/SEARCH]"
    )

    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": query}
    ]

    raw = query_llm_blocking(messages, max_tokens=400, use_fast=True)
    if not raw:
        return {'target_docs': [], 'queries': [query], 'reasoning': ''}

    result = {'target_docs': [], 'target_filenames': [], 'queries': [], 'reasoning': ''}

    name_to_file = state.get('doc_name_to_filename', {})

    for line in raw.strip().split('\n'):
        line = line.strip()
        if line.upper().startswith('DOCS:'):
            nums_str = line.split(':', 1)[1].strip()
            try:
                nums = [int(n.strip()) for n in re.split(r'[,\s]+', nums_str) if n.strip().isdigit()]
                nice_names = [doc_list[n - 1] for n in nums if 0 < n <= len(doc_list)]
                result['target_docs'] = nice_names
                # Convert to filenames for ChromaDB source filtering
                result['target_filenames'] = [
                    name_to_file[n] for n in nice_names if n in name_to_file
                ]
            except (ValueError, IndexError):
                pass
        elif line.upper().startswith('REASON:'):
            result['reasoning'] = line.split(':', 1)[1].strip()

    # Extract search queries from [SEARCH]...[/SEARCH] block
    parsed = parse_orchestrator_response(raw)
    action, content, meta = parsed
    if isinstance(meta, dict) and meta.get('queries'):
        result['queries'] = meta['queries']

    # Fallback: if no queries parsed, use the query itself
    if not result['queries']:
        result['queries'] = [query]

    return result


def orchestrator_decide(query: str, history: list[dict]) -> tuple:
    """First 0.8B call: decide whether to answer directly or search docs."""
    doc_list_str = ", ".join(state['document_list_cache']) if state['document_list_cache'] else "(none)"
    prompt_template = CFG["prompts"].get("orchestrator_initial", "")
    system = prompt_template.format(doc_list=doc_list_str)

    messages = [{"role": "system", "content": system}]
    for msg in history[-4:]:
        messages.append(msg)
    messages.append({"role": "user", "content": query})

    max_tok = CFG["pipeline"]["search_query_max_tokens"]
    raw = query_llm_blocking(messages, max_tokens=max_tok, use_fast=True)
    if not raw:
        return ('search', '', {'queries': [query]}), "(no response)"
    return parse_orchestrator_response(raw), raw


def orchestrator_score(query: str, chunks: list[dict]) -> list[int]:
    """Fast model quick pass: rank each chunk by relevance. Returns list of ranks (1=best).
    
    Limits input size to keep fast model responsive (< 5s target).
    """
    n = len(chunks)
    score_n = min(n, CFG["pipeline"].get("score_max_chunks", 20))
    excerpts = ""
    for i, c in enumerate(chunks[:score_n], 1):
        src = re.sub(r'\.[a-zA-Z0-9]+$', '', c["source"].replace("_", " "))
        excerpts += f"\nExcerpt {i} ({src}, p{c['page']}): {c['text'][:300]}\n"

    prompt_template = CFG["prompts"].get("orchestrator_score", "")
    system = prompt_template.format(query=query, excerpts=excerpts, count=score_n)

    messages = [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": query})

    max_tok = max(60, score_n * 4)
    raw = query_llm_blocking(messages, max_tokens=max_tok, use_fast=True)
    if not raw:
        return list(range(1, n + 1))

    try:
        import ast
        match = re.search(r'\[[\d,\s]+\]', raw)
        if match:
            ranks = ast.literal_eval(match.group(0))
            mid = (score_n + 1) // 2
            while len(ranks) < score_n:
                ranks.append(mid)
            ranks = ranks[:score_n]
            for i in range(score_n, n):
                ranks.append(score_n + (i - score_n) + 1)
            return ranks
    except Exception as e:
        print(f"  ⚠️ Rank parse error: {e}")
    return list(range(1, n + 1))


def orchestrator_evaluate(query: str, chunks: list[dict], round_num: int,
                          max_rounds: int = None,
                          previous_queries: list[str] = None,
                          pipe_cfg_override: dict = None) -> tuple:
    """After retrieval: fast model evaluates chunks and decides next action.
    
    Keeps excerpt count and sizes small for fast model responsiveness.
    """
    pipe_cfg = pipe_cfg_override or CFG["pipeline"]
    if max_rounds is None:
        max_rounds = pipe_cfg.get("max_search_rounds", CFG["pipeline"]["max_search_rounds"])

    # Limit chunks shown to fast model (keep it fast)
    eval_max_chunks = pipe_cfg.get("eval_max_chunks", 10)
    eval_chunks = chunks[:eval_max_chunks]

    # Build excerpts with uniform expansion limits
    excerpts = ""
    expanded_count = 0
    max_expand = 5  # Uniform expansion limit for all sources
    for i, c in enumerate(eval_chunks, 1):
        src = re.sub(r'\.[a-zA-Z0-9]+$', '', c["source"].replace("_", " "))

        should_expand = (c.get("chunk_index", -1) >= 0
                         and state['chunk_index']
                         and expanded_count < max_expand)
        if should_expand:
            expanded_count += 1
            excerpt_text = expand_chunk(c["source"], c["page"], c["chunk_index"])
            excerpt_text = excerpt_text[:pipe_cfg.get("eval_excerpt_max_chars", 500)]
        else:
            excerpt_text = c["text"][:pipe_cfg.get("eval_excerpt_short_chars", 200)]
        excerpts += f"\n--- Excerpt {i} ({src}, p{c['page']}) ---\n{excerpt_text}\n"

    diversity_note = ""

    prev_queries_note = ""
    if previous_queries:
        prev_queries_note = "\nPrevious search queries tried: " + ", ".join(
            f'"{q}"' for q in previous_queries[-6:]) + "\nUse DIFFERENT keywords this time.\n"

    round_note = ""
    if round_num >= max_rounds:
        round_note = "\nThis is your LAST search round. You MUST choose [ESCALATE] now. Do NOT use [SEARCH].\n"

    prompt_template = CFG["prompts"].get("orchestrator_evaluate", "")
    system = prompt_template.format(
        query=query, excerpts=excerpts,
        round_note=round_note, prev_queries_note=prev_queries_note,
        diversity_note=diversity_note)

    messages = [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": query})

    max_tok = pipe_cfg["orchestrator_max_tokens"]
    raw = query_llm_blocking(messages, max_tokens=max_tok, use_fast=True)
    if not raw:
        return ('done', "I couldn't process the documentation. Please try again.", {}), "(no response)"

    # Detect and truncate repetition loops (common with small models)
    lines = raw.split('\n')
    seen_lines = set()
    truncated_lines = []
    repeat_count = 0
    for line in lines:
        stripped = line.strip()
        if stripped in seen_lines and len(stripped) > 20:
            repeat_count += 1
            if repeat_count >= 3:
                break
        else:
            repeat_count = 0
        seen_lines.add(stripped)
        truncated_lines.append(line)
    raw = '\n'.join(truncated_lines)

    # Check for [REASON] tag — tells expert to use deep reasoning
    needs_reasoning = '[REASON]' in raw
    parsed = parse_orchestrator_response(raw)
    action, content, meta = parsed
    if isinstance(meta, dict):
        meta['needs_reasoning'] = needs_reasoning
    return (action, content, meta), raw


# ── Expert message builder ────────────────────────────────────────────────────

def build_expert_messages(query: str, draft: str, chunks: list[dict],
                          history: list[dict],
                          is_remote: bool = False,
                          context_mode: str = "auto") -> list[dict]:
    """Build messages for the expert model with curated context.

    context_mode controls chunk expansion strategy:
      - "comprehensive": many chunks, minimal expansion (for "list ALL" queries)
      - "focused": fewer chunks, full expansion (for single-topic lookups)
      - "diverse": medium expansion, prioritize source variety (for multi-step)
      - "auto": detect from query text
    """

    # Auto-detect or override context mode from query
    q_lower = query.lower()
    # Only true broad enumeration queries should be comprehensive
    # Require "list all/every" as adjacent phrase (not scattered across query)
    import re as _re
    query_wants_comprehensive = bool(
        _re.search(r'\blist\s+(all|every)\b', q_lower)
        or 'enumerate ' in q_lower
    )
    query_wants_diverse = any(w in q_lower for w in
        ['step', 'walk through', 'deploy', 'configure', 'procedure', 'complete', 'every '])

    if context_mode == "auto":
        if query_wants_comprehensive:
            context_mode = "comprehensive"
        elif query_wants_diverse:
            context_mode = "diverse"
        else:
            context_mode = "focused"
    elif query_wants_comprehensive and context_mode != "comprehensive":
        # Only override for strong "list all/every" adjacent phrasing
        print(f"  📐 Override: evaluator said '{context_mode}' but query has 'list all/every' → comprehensive")
        context_mode = "comprehensive"

    print(f"  📐 Context mode: {context_mode}")

    excerpts = ""
    base_max_ctx = CFG.get("pipeline_remote" if is_remote else "pipeline_local", {}).get("max_context_tokens", CFG["generation"]["max_context_tokens"])

    # Dynamic token budget based on context mode
    mode_budget_ratio = {"comprehensive": 0.95, "diverse": 0.90, "focused": 0.82}
    max_ctx_tokens = int(base_max_ctx * mode_budget_ratio.get(context_mode, 0.90))
    print(f"  📐 Token budget: {max_ctx_tokens} est. tokens (base={base_max_ctx}, mode={context_mode})")

    excerpts_included = 0
    token_count = 0

    # For comprehensive mode, add a content index so the expert scans ALL excerpts
    if context_mode == "comprehensive" and len(chunks) > 10:
        sources_pages = {}
        for i, c in enumerate(chunks, 1):
            src_short = re.sub(r'\.[a-zA-Z0-9]+$', '', c["source"].replace("_", " "))
            sources_pages.setdefault(src_short, []).append(f"#{i}")
        index_lines = ["CONTENT INDEX (scan ALL excerpts thoroughly):"]
        for src, nums in sources_pages.items():
            index_lines.append(f"  - {src}: excerpts {', '.join(nums[:8])}")
        excerpts = "\n".join(index_lines) + "\n"
    else:
        excerpts = ""

    # First pass: build excerpt texts and collect parameter values for summary
    all_param_values = {}  # param_name -> {value: [excerpt_nums]}
    excerpt_entries = []
    for i, c in enumerate(chunks, 1):
        src = c["source"].replace("_", " ")
        src = re.sub(r'\.[a-zA-Z0-9]+$', '', src)
        if c.get("chunk_index", -1) >= 0 and state['chunk_index']:
            if context_mode == "comprehensive":
                text = deep_expand_chunk(c["source"], c["page"], max_tokens=300)
            elif context_mode == "diverse":
                text = deep_expand_chunk(c["source"], c["page"], max_tokens=400)
            else:
                text = expand_chunk(c["source"], c["page"], c["chunk_index"])
        else:
            text = c["text"]

        # Extract parameter values for per-excerpt annotation AND global summary
        _params = re.findall(r'"([A-Z][a-z]+[A-Z][a-zA-Z0-9_]*)"\s*:\s*"([^"]*)"', text)
        param_annotation = ""
        if _params:
            param_summary = ", ".join(f"{k}={v}" for k, v in dict(_params).items())
            param_annotation = f" [PARAMETER VALUES: {param_summary}]"
            for k, v in _params:
                all_param_values.setdefault(k, {}).setdefault(v, []).append(str(i))

        prev_label = " [FROM PREVIOUS CONVERSATION TURN]" if c.get("_from_previous") else ""
        excerpt_entries.append({
            "header": f"\n--- Excerpt {i} ({src}, p{c['page']}){prev_label}{param_annotation} ---\n{text}\n",
        })

    # Build FOCUSED parameter summary — only params explicitly named in query
    # Keep it minimal to avoid eating token budget
    param_index = ""
    if all_param_values:
        query_lower = query.lower()
        relevant_params = {}
        for pname in all_param_values:
            if pname.lower() in query_lower:
                relevant_params[pname] = all_param_values[pname]
        if relevant_params and sum(len(v) for v in relevant_params.values()) <= 10:
            lines = ["KEY PARAMETER VALUES FOUND (use these exact values in your answer):"]
            for pname in sorted(relevant_params.keys()):
                vals = relevant_params[pname]
                val_parts = []
                for v, enums in sorted(vals.items()):
                    val_parts.append(f'"{v}" (excerpt {", ".join(enums[:3])})')
                lines.append(f"  {pname}: {' | '.join(val_parts)}")
            param_index = "\n".join(lines) + "\n\n"

    # Second pass: assemble excerpts with token budget
    excerpts += param_index
    for entry in excerpt_entries:
        excerpt_tokens = estimate_tokens(entry["header"])
        if estimate_tokens(excerpts) + excerpt_tokens > max_ctx_tokens:
            print(f"  📏 Expert context truncated at {excerpts_included}/{len(chunks)} excerpts ({estimate_tokens(excerpts)} est. tokens, max={max_ctx_tokens})")
            break
        excerpts += entry["header"]
        excerpts_included += 1
    else:
        print(f"  📏 Expert context: all {excerpts_included}/{len(chunks)} excerpts fit ({estimate_tokens(excerpts)} est. tokens, max={max_ctx_tokens})")
    if all_param_values:
        print(f"  📊 Parameter index: {len(all_param_values)} params, {sum(len(v) for v in all_param_values.values())} unique values")

    # Debug: log which included excerpts contain query-relevant terms
    _included_sources = {}
    for c in chunks[:excerpts_included]:
        s = c["source"][:40]
        _included_sources[s] = _included_sources.get(s, 0) + 1
    print(f"  📏 Expert sources: {dict(_included_sources)}")

    prompt_template = CFG["prompts"].get("expert", "")
    # Only include draft section if there's actual draft content
    draft_section = ""
    if draft and draft.strip():
        draft_section = f"\n--- PRELIMINARY DRAFT (may contain errors, verify against excerpts) ---\n{draft[:500]}\n---\n"

    # Include document list so expert knows what sources are available
    doc_list = state.get('document_list_cache', [])
    doc_list_context = ""
    if doc_list:
        doc_list_context = "Available documentation: " + ", ".join(doc_list) + "\n\n"

    system = prompt_template.format(
        draft=draft_section, excerpts=excerpts,
        doc_list_context=doc_list_context,
        excerpt_count=excerpts_included)

    messages = [{"role": "system", "content": system}]
    max_hist = CFG["generation"]["max_history_turns"]
    recent_history = history[-max_hist:]
    token_budget = min(3000, CFG.get("pipeline", {}).get("expert_history_tokens", 2000))
    for msg in reversed(recent_history):
        msg_tokens = estimate_tokens(msg.get("content", ""))
        token_budget -= msg_tokens
        if token_budget < 0:
            break
        messages.insert(1, msg)

    messages.append({"role": "user", "content": query})
    return messages
