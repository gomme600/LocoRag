"""LLM interface — streaming and blocking calls to local and remote models.

Provides estimate_tokens, extract_thinking_conclusion, and four query
functions (stream/blocking × local/remote).  The local functions
transparently route to the remote API when ``_llm_route.use_remote``
is set by the caller (typically in routes.py).
"""

import json
import re
import threading

import requests

from config_mgr import (
    CFG,
    LLAMA_FAST_URL,
    LLAMA_SERVER_URL,
    REMOTE_LLM_BASE,
    REMOTE_LLM_CFG,
    REMOTE_LLM_KEY,
)

# Thread-local LLM routing: when use_remote is True, blocking/stream calls
# are transparently routed to the remote API instead of local llama.cpp.
_llm_route = threading.local()


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: ~3.2 chars per token for technical text."""
    return int(len(text) / 3.2)


def extract_thinking_conclusion(thinking_text: str) -> str:
    """Extract the answer/conclusion portion from model thinking text.

    When the expert model uses all tokens on <think> and produces no content,
    we can often find a usable draft answer near the end of the thinking text.
    Returns extracted text or empty string.
    """
    # Markers that typically precede the final answer/draft in thinking output
    markers = [
        r'(?:Drafting|Draft(?:ing)?|Writing|Constructing|Building)\s+(?:the\s+)?(?:response|answer|output|reply)[:\s]*\n',
        r'(?:Final\s+(?:Answer|Response|Output|Check))[:\s]*\n',
        r'\*\*(?:Answer|Response|Conclusion|Output)[:\s]*\*\*\s*\n',
    ]
    best_pos = -1
    for marker in markers:
        for m in re.finditer(marker, thinking_text, re.IGNORECASE):
            if m.end() > best_pos:
                best_pos = m.end()

    if best_pos > 0:
        conclusion = thinking_text[best_pos:].strip()
        # Trim off any trailing self-correction / meta-commentary
        conclusion = re.split(
            r'\n\s*(?:Self-Correction|Wait,|Actually,|Hmm,|OK,|Let me|I (?:need|should|will))',
            conclusion)[0].strip()
        if len(conclusion) > 50:
            return conclusion

    # Fallback: take the last substantial paragraphs
    paragraphs = [p.strip() for p in thinking_text.split('\n\n') if len(p.strip()) > 30]
    if len(paragraphs) >= 2:
        last = '\n\n'.join(paragraphs[-3:])
        if len(last) > 80:
            return last

    return ""


def query_llm_stream(messages: list[dict], max_tokens: int,
                     cancel_event: threading.Event = None,
                     max_thinking_tokens: int = 0):
    """Stream from the expert model. Routes to remote if _llm_route.use_remote is set.

    If max_thinking_tokens > 0, caps thinking output. When the budget is
    exceeded or a repetition loop is detected, the stream is aborted and
    the caller's existing fallback (extract_thinking_conclusion) handles it.
    """
    if getattr(_llm_route, 'use_remote', False):
        yield from query_remote_stream(messages, max_tokens,
                                        use_fast=False, cancel_event=cancel_event)
        return
    payload = {
        "messages": messages,
        "temperature": CFG["llm"]["temperature"],
        "frequency_penalty": CFG["llm"]["frequency_penalty"],
        "presence_penalty": CFG["llm"]["presence_penalty"],
        "max_tokens": max_tokens,
        "stream": True,
    }
    resp = None
    thinking_buf = ""  # accumulated thinking text for loop detection
    try:
        resp = requests.post(
            f"{LLAMA_SERVER_URL}/v1/chat/completions",
            json=payload, timeout=CFG["llm"]["queue_timeout_seconds"],
            stream=True)
        resp.raise_for_status()
        for line in resp.iter_lines():
            if cancel_event and cancel_event.is_set():
                break
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {})
                        reasoning = delta.get("reasoning_content", "")
                        if reasoning:
                            thinking_buf += reasoning
                            # Budget check
                            if max_thinking_tokens > 0:
                                thinking_toks = len(thinking_buf) // 4
                                if thinking_toks > max_thinking_tokens:
                                    print(f"  ⚠️ Thinking budget exceeded "
                                          f"({thinking_toks} > {max_thinking_tokens})")
                                    yield ("thinking",
                                           "\n⚠️ [Thinking budget reached]\n")
                                    break
                            # Repetition loop detection (check every 500 chars)
                            buf_len = len(thinking_buf)
                            if buf_len > 600 and buf_len % 500 < len(reasoning):
                                window = 200
                                last = thinking_buf[-window:]
                                earlier = thinking_buf[:-window]
                                if last in earlier:
                                    print(f"  ⚠️ Thinking loop detected at "
                                          f"{buf_len} chars — aborting")
                                    yield ("thinking",
                                           "\n⚠️ [Repetition detected]\n")
                                    break
                            yield ("thinking", reasoning)
                        content = delta.get("content", "")
                        if content:
                            # Strip stray think tags when reasoning is disabled
                            content = content.replace("</think>", "").replace("<think>", "")
                            if content:
                                yield ("content", content)
                    except json.JSONDecodeError:
                        continue
    except requests.exceptions.ConnectionError:
        yield ("content", "❌ Cannot connect to the LLM server. Please wait for it to start.")
    except requests.exceptions.Timeout:
        yield ("content", "❌ Server busy. Please try again shortly.")
    except GeneratorExit:
        pass
    except Exception as e:
        yield ("content", f"❌ Error: {str(e)}")
    finally:
        if resp:
            resp.close()


def query_llm_blocking(messages: list[dict], max_tokens: int,
                       use_fast: bool = True) -> str:
    """Non-streaming LLM call. Routes to remote if _llm_route.use_remote is set."""
    if getattr(_llm_route, 'use_remote', False):
        return query_remote_blocking(messages, max_tokens, use_fast=use_fast)
    url = LLAMA_FAST_URL if use_fast else LLAMA_SERVER_URL
    payload = {
        "messages": messages,
        "temperature": CFG["llm"].get("blocking_temperature", 0),
        "max_tokens": max_tokens,
        "stream": False,
    }
    try:
        resp = requests.post(
            f"{url}/v1/chat/completions",
            json=payload, timeout=CFG["llm"].get("blocking_timeout_seconds", 120))
        if resp.status_code != 200:
            print(f"  ⚠️  LLM blocking error {resp.status_code}: {resp.text[:300]}")
            return ""
        data = resp.json()
        msg = data["choices"][0]["message"]
        text = msg.get("content", "") or ""
        # Strip thinking blocks — handles both <think>...</think> and
        # bare ...reasoning...</think> (when chat template removes <think> start)
        if "</think>" in text:
            text = text[text.index("</think>") + len("</think>"):].strip()
        else:
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text
    except Exception as e:
        print(f"  ⚠️  query_llm_blocking error: {e}")
        return ""


def _get_remote_config():
    """Get current remote LLM configuration, checking for personal override.
    Returns (base_url, api_key, extra_headers, model_override, is_copilot)."""
    personal = getattr(_llm_route, 'personal_remote', None)
    extra_headers = {}
    model_override = ""
    is_copilot = False
    if personal:
        base_url = personal["base_url"]
        api_key = personal.get("api_key", "dummy")
        model_override = personal.get("model", "")
        is_copilot = "githubcopilot.com" in base_url
        if is_copilot:
            extra_headers = {
                "copilot-integration-id": "vscode-chat",
                "editor-version": "vscode/1.100.0",
                "editor-plugin-version": "copilot-chat/0.26.7",
                "user-agent": "GitHubCopilotChat/0.26.7",
                "openai-intent": "conversation-panel",
                "x-github-api-version": "2025-04-01",
            }
        return base_url, api_key, extra_headers, model_override, is_copilot
    return REMOTE_LLM_BASE, REMOTE_LLM_KEY, extra_headers, model_override, is_copilot


def _chat_url(base_url, is_copilot):
    """Build the chat completions URL. Copilot uses /chat/completions, others /v1/chat/completions."""
    if is_copilot:
        return f"{base_url}/chat/completions"
    return f"{base_url}/v1/chat/completions"


def query_remote_stream(messages: list[dict], max_tokens: int,
                        use_fast: bool = False,
                        cancel_event: threading.Event = None):
    """Stream from the remote OpenAI-compatible API. Yields (type, content) tuples."""
    base_url, api_key, extra_headers, model_override, is_copilot = _get_remote_config()
    model = model_override or (REMOTE_LLM_CFG["fast_model"] if use_fast else REMOTE_LLM_CFG["expert_model"])
    payload = {
        "model": model,
        "messages": messages,
        "temperature": REMOTE_LLM_CFG.get("temperature", 0.3),
        "max_tokens": max_tokens,
        "stream": True,
    }
    headers = {"Content-Type": "application/json"}
    headers.update(extra_headers)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = None
    try:
        resp = requests.post(
            _chat_url(base_url, is_copilot),
            json=payload, headers=headers,
            timeout=CFG["llm"]["queue_timeout_seconds"],
            stream=True)
        resp.raise_for_status()
        for line in resp.iter_lines():
            if cancel_event and cancel_event.is_set():
                break
            if line:
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        choices = chunk.get("choices", [])
                        if not choices:
                            continue
                        delta = choices[0].get("delta", {})
                        # Remote models: reasoning_content may or may not exist
                        reasoning = delta.get("reasoning_content", "")
                        if reasoning:
                            yield ("thinking", reasoning)
                        content = delta.get("content", "")
                        if content:
                            yield ("content", content)
                    except json.JSONDecodeError:
                        continue
    except requests.exceptions.ConnectionError:
        yield ("content", "❌ Cannot connect to remote LLM server. Check network/config.")
    except requests.exceptions.Timeout:
        yield ("content", "❌ Remote LLM server timed out.")
    except requests.exceptions.HTTPError as e:
        body = ""
        try:
            body = resp.text[:500] if resp else ""
        except Exception:
            pass
        print(f"  ⚠️ Remote LLM HTTP {e}: {body}")
        yield ("content", f"❌ Remote LLM error: {str(e)}")
    except GeneratorExit:
        pass
    except Exception as e:
        yield ("content", f"❌ Remote LLM error: {str(e)}")
    finally:
        if resp:
            resp.close()


def query_remote_blocking(messages: list[dict], max_tokens: int,
                          use_fast: bool = True) -> str:
    """Non-streaming call to the remote OpenAI-compatible API."""
    base_url, api_key, extra_headers, model_override, is_copilot = _get_remote_config()
    model = model_override or (REMOTE_LLM_CFG["fast_model"] if use_fast else REMOTE_LLM_CFG["expert_model"])
    payload = {
        "model": model,
        "messages": messages,
        "temperature": CFG["llm"].get("blocking_temperature", 0),
        "max_tokens": max_tokens,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    headers.update(extra_headers)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        resp = requests.post(
            _chat_url(base_url, is_copilot),
            json=payload, headers=headers, timeout=CFG["llm"].get("blocking_timeout_seconds", 120))
        if resp.status_code != 200:
            print(f"  ⚠️  Remote LLM blocking error {resp.status_code}: {resp.text[:300]}")
            return ""
        data = resp.json()
        choices = data.get("choices", [])
        if not choices:
            print(f"  ⚠️  Remote LLM returned empty choices")
            return ""
        msg = choices[0].get("message", {})
        text = msg.get("content", "") or ""
        # Strip thinking blocks if present
        if "</think>" in text:
            text = text[text.index("</think>") + len("</think>"):].strip()
        else:
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return text
    except Exception as e:
        print(f"  ⚠️  query_remote_blocking error: {e}")
        return ""
