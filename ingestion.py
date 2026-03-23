"""Document ingestion pipeline for the documentation chatbot.

Handles PDF/XML extraction, chunking (smart section-aware and JIRA-specific),
BM25 index construction, ChromaDB collection management, incremental ingestion,
and a background file-watcher that re-ingests when documents change.

Shared mutable state lives in the module-level ``state`` dict so that the main
application (app.py) can initialise it at startup and every helper in this
module can read/update it without scattered ``global`` declarations.
"""

import os
import re
import json
import hashlib
import shutil
import time
import threading
import html as html_mod
import xml.etree.ElementTree as ET

from pypdf import PdfReader
import chromadb
from rank_bm25 import BM25Okapi

from config_mgr import CFG, DOCS_DIR, CHROMA_DIR, COLLECTION_NAME, SUPPORTED_EXTENSIONS

# ── Shared state — populated by app.py at startup ─────────────────────────────
state = {
    'chroma_client': None,
    'collection': None,
    'docs_hash': None,
    'document_list_cache': [],
    'doc_tags': {},           # {filename: [tag1, tag2, ...]}
    'doc_content_types': {},  # {filename: "jira" | "xml" | "pdf" | ...}
    'doc_descriptions': {},   # {nice_name: brief description}
    'chunk_texts': [],
    'chunk_metadata': [],
    'chunk_index': {},
    'bm25_index': None,
    'ingest_lock': threading.Lock(),
}

# ── Ingestion progress tracking ───────────────────────────────────────────────
ingest_progress = {
    'active': False,
    'phase': '',           # 'extracting', 'chunking', 'indexing', 'building_bm25'
    'current_file': '',
    'files_done': 0,
    'files_total': 0,
    'chunks_processed': 0,
    'started_at': 0,
}

# ── ChromaDB initialisation ───────────────────────────────────────────────────

def init_chroma():
    os.makedirs(CHROMA_DIR, exist_ok=True)
    state['chroma_client'] = chromadb.PersistentClient(path=CHROMA_DIR)
    state['collection'] = state['chroma_client'].get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    return state['collection']


# ── Document-list helpers ─────────────────────────────────────────────────────

def compute_docs_hash() -> str:
    h = hashlib.sha256()
    for fname in sorted(os.listdir(DOCS_DIR)):
        if fname.lower().endswith(SUPPORTED_EXTENSIONS):
            fpath = os.path.join(DOCS_DIR, fname)
            h.update(fname.encode())
            h.update(str(os.path.getmtime(fpath)).encode())
            h.update(str(os.path.getsize(fpath)).encode())
    return h.hexdigest()[:16]


def _detect_xml_content_type(fpath: str) -> str:
    """Quick check if an XML file is JIRA RSS format. Returns 'jira' or 'xml'."""
    try:
        tree = ET.parse(fpath)
        root = tree.getroot()
        channel = root.find('channel')
        if channel is not None:
            items = channel.findall('item')
            if items and items[0].find('key') is not None:
                return 'jira'
    except Exception:
        pass
    return 'xml'


def update_document_list():
    state['document_list_cache'] = []
    state['doc_tags'] = {}
    state['doc_content_types'] = {}
    state['doc_name_to_filename'] = {}  # nice_name → filename for source filtering
    state['doc_filename_to_name'] = {}  # filename → nice_name
    manifest = _load_manifest()
    if os.path.isdir(DOCS_DIR):
        for fname in sorted(os.listdir(DOCS_DIR)):
            if fname.lower().endswith(SUPPORTED_EXTENSIONS):
                nice_name = fname.replace("_", " ")
                for ext in SUPPORTED_EXTENSIONS:
                    nice_name = nice_name.replace(ext, "").replace(ext.upper(), "")
                nice_name = nice_name.strip()
                state['document_list_cache'].append(nice_name)
                state['doc_name_to_filename'][nice_name] = fname
                state['doc_filename_to_name'][fname] = nice_name
                # Load tags from manifest
                entry = manifest.get(fname)
                if isinstance(entry, dict) and "tags" in entry:
                    state['doc_tags'][fname] = entry["tags"]
                else:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in ('.pdf', '.docx', '.doc', '.txt', '.md', '.html'):
                        state['doc_tags'][fname] = ["documentation"]
                    elif ext in ('.xml',):
                        state['doc_tags'][fname] = ["data"]
                    elif ext in ('.png', '.jpg', '.jpeg', '.tiff', '.bmp'):
                        state['doc_tags'][fname] = ["schematic"]
                    else:
                        state['doc_tags'][fname] = ["other"]
                # Load content_type from manifest
                if isinstance(entry, dict) and "content_type" in entry:
                    state['doc_content_types'][fname] = entry["content_type"]
                else:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext == '.xml':
                        fpath = os.path.join(DOCS_DIR, fname)
                        state['doc_content_types'][fname] = _detect_xml_content_type(fpath)
                    else:
                        state['doc_content_types'][fname] = ext.lstrip('.')


def generate_document_descriptions():
    """Generate brief content-based descriptions for each document from its chunks."""
    collection = state.get('collection')
    if not collection:
        return
    import re as _re
    SKIP_TERMS = {
        'TOULOUSE', 'FRANCE', 'CEDEX', 'SHEET', 'TRACKING',
        'EVOLUTION', 'MEMO', 'PAGE', 'ANY', 'THE', 'FOR', 'AND',
        'THIS', 'FROM', 'WITH', 'ARE', 'NOT', 'THAT', 'WILL',
        'BEEN', 'HAVE', 'HAS', 'WAS', 'WERE', 'ALL', 'CAN',
        'MAY', 'BUT', 'EACH', 'USE', 'ONLY', 'THAN', 'WHEN',
        'III', 'SOFTWA', 'CONSTRAINTS', 'PRESENTATION', 'GENERAL',
        'REQUIREMENTS', 'DESCRIPTION', 'STRUCTURE', 'MODULE',
        'SERVICE', 'MANAGER',
    }
    descriptions = {}
    for nice_name in state.get('document_list_cache', []):
        fname = state.get('doc_name_to_filename', {}).get(nice_name)
        if not fname:
            continue
        try:
            result = collection.get(
                where={"source": fname},
                include=["documents", "metadatas"],
                limit=1000
            )
            if not result or not result["documents"]:
                continue
            # Scan ALL chunk texts for technical terms (fast regex scan)
            dbus_paths = set()
            camel_terms = set()
            acronyms = set()
            for doc_text in result["documents"]:
                dbus_paths.update(_re.findall(r'(?:com|org)\.\w+(?:\.\w+){1,3}', doc_text))
                camel_terms.update(_re.findall(r'\b[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+\b', doc_text))
                for t in _re.findall(r'\b[A-Z]{3,8}\b', doc_text):
                    if t not in SKIP_TERMS:
                        acronyms.add(t)
            # Prioritize unique D-Bus paths (shortened) > CamelCase terms
            # Shorten D-Bus: keep top-level services only
            dbus_services = set()
            for p in dbus_paths:
                parts = p.split('.')
                if len(parts) >= 3:
                    dbus_services.add('.'.join(parts[:3]))
            terms = []
            for t in sorted(dbus_services)[:4]:
                terms.append(t)
            # Group CamelCase params by prefix (take 1 per group for brevity)
            camel_groups = {}
            for t in camel_terms:
                prefix = t[:7] if len(t) > 7 else t
                if prefix not in camel_groups:
                    camel_groups[prefix] = t
            for t in sorted(camel_groups.values())[:12]:
                terms.append(t)
            for t in sorted(camel_terms)[:4]:
                if t not in SKIP_TERMS:
                    terms.append(t)
            for t in sorted(acronyms)[:3]:
                terms.append(t)
            seen = set()
            unique_terms = []
            for t in terms:
                if t not in seen:
                    seen.add(t)
                    unique_terms.append(t)

            tags = state.get('doc_tags', {}).get(fname, [])
            term_str = ", ".join(unique_terms[:25]) if unique_terms else ""
            desc = f"[{', '.join(tags)}]"
            if term_str:
                desc += f" Key terms: {term_str}"
            descriptions[nice_name] = desc
        except Exception:
            pass
    state['doc_descriptions'] = descriptions
    if descriptions:
        print(f"  📝 Generated descriptions for {len(descriptions)} documents")


# ── Text extraction ───────────────────────────────────────────────────────────

def strip_boilerplate(text: str) -> str:
    text = re.sub(r'©\s*20\d{2}[^\n]*\n', '', text)
    return text.strip()


def extract_text_from_pdf(path: str) -> list[dict]:
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text()
        if text and text.strip():
            pages.append({"text": strip_boilerplate(text), "page": i + 1})
    return pages


HTML_TAG_RE = re.compile(r'<[^>]+>')


def _clean_html(text: str) -> str:
    """Strip HTML tags and decode entities."""
    if not text:
        return ""
    text = html_mod.unescape(text)
    text = HTML_TAG_RE.sub(' ', text)
    return re.sub(r'\s+', ' ', text).strip()


def extract_items_from_xml(path: str) -> list[dict]:
    """Extract content from an XML file, auto-detecting the format.

    Supported formats:
      - JIRA RSS export (<rss>/<channel>/<item> with <key>, <summary>, …)
      - Generic XML (any other structure → readable key/value text)

    Each returned dict has 'text', 'page', and '_content_type' ("jira" | "xml").
    """
    try:
        tree = ET.parse(path)
    except ET.ParseError as e:
        print(f"  ⚠️  XML parse error in {path}: {e}")
        return []

    root = tree.getroot()

    # Auto-detect: JIRA RSS export has <channel> → <item> with <key> children
    channel = root.find('channel')
    if channel is not None:
        items = channel.findall('item')
        if items and items[0].find('key') is not None:
            return _extract_jira_xml(channel, items)

    # Generic XML fallback
    return _extract_generic_xml(root)


def _extract_jira_xml(channel, items) -> list[dict]:
    """Parse JIRA RSS/XML export into structured issue texts."""
    pages = []
    for idx, item in enumerate(items, 1):
        key = item.findtext('key', '').strip()
        summary = item.findtext('summary', '').strip()
        description = _clean_html(item.findtext('description', ''))
        status = item.findtext('status', '').strip()
        priority = item.findtext('priority', '').strip()
        issue_type = item.findtext('type', '').strip()
        assignee = item.findtext('assignee', '').strip()
        created = item.findtext('created', '').strip()
        resolved = item.findtext('resolved', '').strip()
        fix_version = item.findtext('fixVersion', '').strip()
        component = item.findtext('component', '').strip()

        labels_el = item.find('labels')
        labels = []
        if labels_el is not None:
            for lbl in labels_el.findall('label'):
                if lbl.text and lbl.text.strip():
                    labels.append(lbl.text.strip())

        comments_el = item.find('comments')
        comment_texts = []
        if comments_el is not None:
            for comment in comments_el.findall('comment'):
                author = comment.get('author', 'unknown')
                body = _clean_html(comment.text or '')
                if body:
                    comment_texts.append(f"[{author}]: {body}")

        parts = [f"[{key}] {summary}"]
        if issue_type:
            parts.append(f"Type: {issue_type}")
        if status:
            parts.append(f"Status: {status}")
        if priority:
            parts.append(f"Priority: {priority}")
        if assignee:
            parts.append(f"Assignee: {assignee}")
        if component:
            parts.append(f"Component: {component}")
        if fix_version:
            parts.append(f"Fix Version: {fix_version}")
        if labels:
            parts.append(f"Labels: {', '.join(labels)}")
        if created:
            parts.append(f"Created: {created}")
        if resolved:
            parts.append(f"Resolved: {resolved}")
        if description:
            parts.append(f"\nDescription:\n{description}")
        if comment_texts:
            parts.append(f"\nComments:\n" + "\n".join(comment_texts))

        text = "\n".join(parts).strip()
        if text and len(text) > 20:
            pages.append({"text": text, "page": idx, "_content_type": "jira"})

    return pages


def _extract_generic_xml(root) -> list[dict]:
    """Parse any non-JIRA XML file into readable text sections.

    Groups content by top-level children. Each top-level element becomes
    one 'page'. Nested elements are flattened to indented key: value lines.
    """
    # Strip namespace prefixes for readability
    def _strip_ns(tag):
        return tag.split('}', 1)[-1] if '}' in tag else tag

    def _element_to_text(el, depth=0):
        """Recursively convert an element to indented key:value text."""
        tag = _strip_ns(el.tag)
        indent = "  " * depth
        lines = []

        # Element attributes
        attrs = {_strip_ns(k): v for k, v in el.attrib.items()}
        attr_str = ", ".join(f"{k}={v}" for k, v in attrs.items()) if attrs else ""

        children = list(el)
        text = (el.text or '').strip()

        if not children and text:
            # Leaf node with text
            label = f"{tag} ({attr_str})" if attr_str else tag
            lines.append(f"{indent}{label}: {text}")
        elif not children and attr_str:
            # Leaf node with only attributes
            lines.append(f"{indent}{tag}: {attr_str}")
        elif children:
            # Container node
            label = f"{tag} ({attr_str})" if attr_str else tag
            lines.append(f"{indent}{label}:")
            if text:
                lines.append(f"{indent}  {text}")
            for child in children:
                lines.extend(_element_to_text(child, depth + 1))
        # Skip empty nodes with no text, attrs, or children

        # Tail text (text after closing tag, before next sibling)
        tail = (el.tail or '').strip()
        if tail:
            lines.append(f"{indent}{tail}")

        return lines

    pages = []
    top_children = list(root)

    if not top_children:
        # Root has only text
        text = (root.text or '').strip()
        if text and len(text) > 20:
            pages.append({"text": text, "page": 1, "_content_type": "xml"})
        return pages

    # If there are many identical top-level tags (e.g. <record>, <entry>, <row>),
    # each becomes its own page (like JIRA items).
    # Otherwise, group all children into a single page.
    tag_counts = {}
    for child in top_children:
        tag = _strip_ns(child.tag)
        tag_counts[tag] = tag_counts.get(tag, 0) + 1

    most_common_tag = max(tag_counts, key=tag_counts.get)
    is_record_list = tag_counts[most_common_tag] >= 3

    if is_record_list:
        # Each repeated element is its own page (like rows/records/items)
        for idx, child in enumerate(top_children, 1):
            lines = _element_to_text(child, depth=0)
            text = "\n".join(lines).strip()
            if text and len(text) > 20:
                pages.append({"text": text, "page": idx, "_content_type": "xml"})
    else:
        # Few top-level children — combine into one page per child
        for idx, child in enumerate(top_children, 1):
            lines = _element_to_text(child, depth=0)
            text = "\n".join(lines).strip()
            if text and len(text) > 20:
                pages.append({"text": text, "page": idx, "_content_type": "xml"})

    return pages


# ── Additional file extractors ────────────────────────────────────────────────

def extract_text_from_docx(path: str) -> list[dict]:
    """Extract text from .docx files using python-docx."""
    try:
        from docx import Document
        doc = Document(path)
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        if text.strip():
            return [{"text": text, "page": 1}]
    except Exception as e:
        print(f"  ⚠️  DOCX extraction error: {e}")
    return []


def extract_text_from_doc(path: str) -> list[dict]:
    """Extract text from legacy .doc files using antiword."""
    try:
        import subprocess
        text = subprocess.check_output(
            ["antiword", path], stderr=subprocess.DEVNULL, timeout=30
        ).decode("utf-8", errors="replace")
        if text.strip():
            return [{"text": text, "page": 1}]
    except FileNotFoundError:
        print("  ⚠️  antiword not installed — cannot parse .doc files")
    except Exception as e:
        print(f"  ⚠️  DOC extraction error: {e}")
    return []


def extract_text_from_xlsx(path: str) -> list[dict]:
    """Extract text from .xlsx files using openpyxl."""
    try:
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        pages = []
        for sheet_name in wb.sheetnames:
            rows = []
            ws = wb[sheet_name]
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None]
                if cells:
                    rows.append(" | ".join(cells))
            if rows:
                text = f"Sheet: {sheet_name}\n" + "\n".join(rows)
                pages.append({"text": text, "page": wb.sheetnames.index(sheet_name) + 1})
        wb.close()
        return pages
    except Exception as e:
        print(f"  ⚠️  XLSX extraction error: {e}")
    return []


def extract_text_from_xls(path: str) -> list[dict]:
    """Extract text from legacy .xls files using xlrd."""
    try:
        import xlrd
        wb = xlrd.open_workbook(path)
        pages = []
        for si in range(wb.nsheets):
            sheet = wb.sheet_by_index(si)
            rows = []
            for ri in range(sheet.nrows):
                cells = [str(c) for c in sheet.row_values(ri) if c]
                if cells:
                    rows.append(" | ".join(cells))
            if rows:
                text = f"Sheet: {sheet.name}\n" + "\n".join(rows)
                pages.append({"text": text, "page": si + 1})
        return pages
    except Exception as e:
        print(f"  ⚠️  XLS extraction error: {e}")
    return []


def extract_text_from_pptx(path: str) -> list[dict]:
    """Extract text from .pptx files using python-pptx."""
    try:
        from pptx import Presentation
        prs = Presentation(path)
        pages = []
        for i, slide in enumerate(prs.slides, 1):
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    texts.append(shape.text)
            if texts:
                pages.append({"text": "\n".join(texts), "page": i})
        return pages
    except Exception as e:
        print(f"  ⚠️  PPTX extraction error: {e}")
    return []


def extract_text_from_ppt(path: str) -> list[dict]:
    """Extract text from legacy .ppt files using catppt."""
    try:
        import subprocess
        text = subprocess.check_output(
            ["catppt", path], stderr=subprocess.DEVNULL, timeout=30
        ).decode("utf-8", errors="replace")
        if text.strip():
            return [{"text": text, "page": 1}]
    except FileNotFoundError:
        print("  ⚠️  catppt not installed — cannot parse .ppt files")
    except Exception as e:
        print(f"  ⚠️  PPT extraction error: {e}")
    return []


def extract_text_from_csv(path: str, delimiter: str = None) -> list[dict]:
    """Extract text from CSV/TSV files."""
    try:
        import csv
        if delimiter is None:
            delimiter = "\t" if path.lower().endswith(".tsv") else ","
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f, delimiter=delimiter)
            rows = [" | ".join(row) for row in reader if any(c.strip() for c in row)]
        if rows:
            return [{"text": "\n".join(rows), "page": 1}]
    except Exception as e:
        print(f"  ⚠️  CSV extraction error: {e}")
    return []


def extract_text_from_image(path: str) -> list[dict]:
    """Extract text from images using OCR (tesseract)."""
    try:
        from PIL import Image
        import pytesseract
        img = Image.open(path)
        text = pytesseract.image_to_string(img)
        if text and text.strip():
            return [{"text": text.strip(), "page": 1}]
    except FileNotFoundError:
        print("  ⚠️  tesseract not installed — cannot OCR images")
    except Exception as e:
        print(f"  ⚠️  Image OCR error: {e}")
    return []


def extract_text_from_html(path: str) -> list[dict]:
    """Extract text from HTML files using BeautifulSoup."""
    try:
        from bs4 import BeautifulSoup
        with open(path, encoding="utf-8", errors="replace") as f:
            soup = BeautifulSoup(f, "html.parser")
        text = soup.get_text(separator="\n", strip=True)
        if text.strip():
            return [{"text": text, "page": 1}]
    except Exception as e:
        print(f"  ⚠️  HTML extraction error: {e}")
    return []


def extract_text_from_markdown(path: str) -> list[dict]:
    """Extract text from Markdown/RST files."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if text.strip():
            return [{"text": text, "page": 1}]
    except Exception as e:
        print(f"  ⚠️  Markdown extraction error: {e}")
    return []


def extract_text_from_plaintext(path: str) -> list[dict]:
    """Extract text from plain text and log files."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        if text.strip():
            return [{"text": text, "page": 1}]
    except Exception as e:
        print(f"  ⚠️  Text extraction error: {e}")
    return []


def extract_text_from_json_file(path: str) -> list[dict]:
    """Extract text from JSON files by recursively collecting string values."""
    def _collect_strings(obj):
        texts = []
        if isinstance(obj, str):
            if len(obj.strip()) > 3:
                texts.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                texts.extend(_collect_strings(v))
        elif isinstance(obj, list):
            for item in obj:
                texts.extend(_collect_strings(item))
        return texts
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        strings = _collect_strings(data)
        text = "\n".join(strings)
        if text.strip():
            return [{"text": text, "page": 1}]
    except Exception as e:
        print(f"  ⚠️  JSON extraction error: {e}")
    return []


# File extraction router — maps extensions to extractor functions
_EXTRACTOR_MAP = {
    '.pdf': extract_text_from_pdf,
    '.xml': extract_items_from_xml,
    '.docx': extract_text_from_docx,
    '.doc': extract_text_from_doc,
    '.xlsx': extract_text_from_xlsx,
    '.xls': extract_text_from_xls,
    '.pptx': extract_text_from_pptx,
    '.ppt': extract_text_from_ppt,
    '.csv': extract_text_from_csv,
    '.tsv': extract_text_from_csv,
    '.png': extract_text_from_image,
    '.jpg': extract_text_from_image,
    '.jpeg': extract_text_from_image,
    '.tiff': extract_text_from_image,
    '.bmp': extract_text_from_image,
    '.gif': extract_text_from_image,
    '.html': extract_text_from_html,
    '.htm': extract_text_from_html,
    '.md': extract_text_from_markdown,
    '.rst': extract_text_from_markdown,
    '.txt': extract_text_from_plaintext,
    '.log': extract_text_from_plaintext,
    '.json': extract_text_from_json_file,
}


# ── Auto-tagging ──────────────────────────────────────────────────────────────

def auto_tag_document(fname: str, sample_chunks: list[str] = None) -> list[str]:
    """Assign up to 3 tags to a document using the small LLM.

    Sends the filename and up to 5 random chunk samples to the fast LLM,
    which classifies the document against the configured tag list.
    Uses local fast LLM when available, remote fast LLM only if remote-only.
    """
    import random
    from config_mgr import LLM_MODE, CFG

    known_tags = CFG.get("document_tags", ["documentation", "jira", "other"])
    tags_list = ", ".join(known_tags)

    # Build sample text from random chunks — keep brief so filename dominates
    sample_text = ""
    if sample_chunks:
        selected = random.sample(sample_chunks, min(3, len(sample_chunks)))
        for i, chunk in enumerate(selected, 1):
            # Take just 150 chars to avoid noise overwhelming the filename signal
            sample_text += f"\nSample {i}: {chunk[:150]}"

    system_prompt = (
        f"Classify a document into EXACTLY 3 tags from ONLY: {tags_list}\n\n"
        f"Tag meanings:\n"
        f"  documentation = technical specs, manuals, software specifications\n"
        f"  jira = bug reports, tickets, JIRA issues, support cases\n"
        f"  schematic = circuit diagrams, PCB layouts, electronic design\n"
        f"  test-results = test reports, command outputs, validation results\n"
        f"  api = D-Bus interfaces, API specs, method calls, endpoints\n"
        f"  configuration = parameters, JSON config, settings files\n"
        f"  network = WiFi, cellular, Ethernet, connectivity\n"
        f"  hardware = hardware specs, components, board variants\n"
        f"  software = software specs, firmware, packages, binaries\n"
        f"  security = encryption, certificates, authentication\n"
        f"  installation = deployment, USB install, setup guides\n"
        f"  troubleshooting = known issues, workarounds, debug\n"
        f"  release-notes = changelogs, version history\n"
        f"  pinout = pin assignments, connectors\n"
        f"  power = power management, supply, modem power\n"
        f"  protocol = CAN, serial, MQTT, communication protocols\n"
        f"  client = customer-specific, OEM configs\n"
        f"  datasheet = component datasheets\n"
        f"  validation = certification, compliance reports\n"
        f"  other = anything that does not fit above\n\n"
        f"You MUST return EXACTLY 3 tags. No more, no less.\n"
        f"Respond with ONLY the 3 tags, comma-separated, nothing else."
    )
    user_msg = f"Filename: {fname}\n{sample_text}"

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_msg}
    ]

    try:
        if LLM_MODE == "remote":
            from llm import _llm_route, query_llm_blocking
            old_remote = getattr(_llm_route, 'use_remote', False)
            _llm_route.use_remote = True
            try:
                raw = query_llm_blocking(messages, max_tokens=30, use_fast=True)
            finally:
                _llm_route.use_remote = old_remote
        else:
            from llm import query_llm_blocking
            raw = query_llm_blocking(messages, max_tokens=30, use_fast=True)

        if raw:
            known_set = set(known_tags)
            parsed = [t.strip().lower() for t in raw.split(",") if t.strip()]
            tags = [t for t in parsed if t in known_set][:3]
            # Pad to 3 if LLM returned fewer
            if len(tags) < 3:
                remaining = [t for t in known_tags if t not in tags]
                # Use simple heuristic from filename to pick likely tags
                fname_lower = fname.lower()
                for t in remaining:
                    if len(tags) >= 3:
                        break
                    if t in fname_lower or any(w in fname_lower for w in t.split('-')):
                        tags.append(t)
                # Still short? Add "other" or first remaining
                while len(tags) < 3 and remaining:
                    candidate = remaining.pop(0)
                    if candidate not in tags:
                        tags.append(candidate)
            if tags:
                print(f"     🤖 LLM tagged: {tags}")
                return tags
    except Exception as e:
        print(f"     ⚠️  LLM tagging failed: {e}")

    # Fallback: extension-based if LLM fails — always return 3 tags
    ext = os.path.splitext(fname)[1].lower()
    fallback_tags = []
    if ext in ('.pdf', '.docx', '.doc', '.txt', '.md', '.html'):
        fallback_tags.append("documentation")
    elif ext in ('.xml',):
        fallback_tags.append("data")
    elif ext in ('.png', '.jpg', '.jpeg', '.tiff', '.bmp'):
        fallback_tags.append("schematic")
    else:
        fallback_tags.append("other")
    # Pad to 3 with heuristic from filename
    fname_lower = fname.lower()
    for t in known_tags:
        if len(fallback_tags) >= 3:
            break
        if t not in fallback_tags and (t in fname_lower or any(w in fname_lower for w in t.split('-'))):
            fallback_tags.append(t)
    while len(fallback_tags) < 3:
        for t in known_tags:
            if t not in fallback_tags:
                fallback_tags.append(t)
                break
        else:
            break
    print(f"     ⚠️  Fallback tags: {fallback_tags}")
    return fallback_tags[:3]


# ── Chunking ──────────────────────────────────────────────────────────────────

COMMAND_PATTERNS = re.compile(
    r'^\s*(\$\s+|dbus-send\s|busctl\s|systemctl\s|ip\s|ifconfig\s|can|test|cat\s|echo\s|'
    r'mount\s|modprobe\s|insmod\s|rmmod\s|grep\s|curl\s|wget\s|stty\s|microcom\s|isotp)',
    re.MULTILINE)

SECTION_HEADER = re.compile(
    r'^((?:[IVX]+\.[\d.]*|[A-Z]\.[\d.]*|\d+\.[\d.]*)\s+[A-Z][^\n]*)', re.MULTILINE)


def smart_chunk(text: str, source: str, page: int) -> list[dict]:
    chunk_size = CFG["retrieval"]["chunk_size"]
    chunk_overlap = CFG["retrieval"]["chunk_overlap"]

    header_matches = list(SECTION_HEADER.finditer(text))
    segments = []
    current_header = ""

    if header_matches:
        pre = text[:header_matches[0].start()].strip()
        if pre:
            segments.append(("", pre))
        for i, m in enumerate(header_matches):
            current_header = m.group(1).strip()
            start = m.end()
            end = header_matches[i + 1].start() if i + 1 < len(header_matches) else len(text)
            body = text[start:end].strip()
            full_section = current_header + "\n" + body if body else current_header
            segments.append((current_header, full_section))
    else:
        for part in re.split(r'\n\s*\n', text):
            if part.strip():
                segments.append(("", part.strip()))

    chunks = []
    current = ""
    current_section = ""
    idx = 0

    def emit_chunk(text_content):
        nonlocal idx
        if not text_content.strip():
            return
        if current_section and current_section not in text_content:
            text_content = f"[{current_section}]\n{text_content.strip()}"
        else:
            text_content = text_content.strip()
        chunks.append({"id": f"{source}::p{page}::chunk_{idx}", "text": text_content,
                       "source": source, "page": page, "chunk_index": idx})
        idx += 1

    for section_header, seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        if section_header:
            current_section = section_header

        has_commands = bool(COMMAND_PATTERNS.search(seg))

        if len(current) + len(seg) < chunk_size:
            current += "\n\n" + seg if current else seg
        elif has_commands and len(seg) < chunk_size:
            emit_chunk(current)
            current = seg
        else:
            emit_chunk(current)
            if len(seg) > chunk_size:
                lines = seg.split('\n')
                current = ""
                for line in lines:
                    if len(current) + len(line) < chunk_size:
                        current += "\n" + line if current else line
                    else:
                        emit_chunk(current)
                        overlap_lines = current.split('\n')[-3:]
                        current = '\n'.join(overlap_lines) + "\n" + line
            else:
                overlap = current[-chunk_overlap:] if len(current) > chunk_overlap else current
                current = overlap + "\n\n" + seg

    emit_chunk(current)
    return chunks


def jira_chunk(text: str, source: str, page: int) -> list[dict]:
    """Chunk a single JIRA issue. Never merges with other issues.

    Each chunk is prefixed with the issue key+summary for searchability.
    """
    chunk_size = CFG["retrieval"]["chunk_size"]

    # Extract the issue key line (first line) for re-prefixing split chunks
    lines = text.split('\n')
    header_line = lines[0] if lines else ""

    if len(text) <= chunk_size:
        return [{"id": f"{source}::p{page}::chunk_0", "text": text,
                 "source": source, "page": page, "chunk_index": 0}]

    # Split large issues at natural boundaries
    chunks = []
    idx = 0

    # Try splitting at description/comments boundary first
    desc_split = text.find("\nComments:\n")
    if desc_split > 0:
        parts = [text[:desc_split], text[desc_split:]]
    else:
        parts = [text]

    for part in parts:
        if len(part) <= chunk_size:
            chunk_text = part.strip()
            if idx > 0 and header_line and not chunk_text.startswith(header_line[:20]):
                chunk_text = f"{header_line}\n{chunk_text}"
            chunks.append({"id": f"{source}::p{page}::chunk_{idx}", "text": chunk_text,
                           "source": source, "page": page, "chunk_index": idx})
            idx += 1
        else:
            # Split within part by lines
            current = ""
            for line in part.split('\n'):
                if len(current) + len(line) + 1 <= chunk_size:
                    current += ("\n" + line) if current else line
                else:
                    if current.strip():
                        chunk_text = current.strip()
                        if idx > 0 and header_line and not chunk_text.startswith(header_line[:20]):
                            chunk_text = f"{header_line}\n{chunk_text}"
                        chunks.append({"id": f"{source}::p{page}::chunk_{idx}", "text": chunk_text,
                                       "source": source, "page": page, "chunk_index": idx})
                        idx += 1
                    current = line
            if current.strip():
                chunk_text = current.strip()
                if idx > 0 and header_line and not chunk_text.startswith(header_line[:20]):
                    chunk_text = f"{header_line}\n{chunk_text}"
                chunks.append({"id": f"{source}::p{page}::chunk_{idx}", "text": chunk_text,
                               "source": source, "page": page, "chunk_index": idx})
                idx += 1

    return chunks


# ── BM25 index ────────────────────────────────────────────────────────────────

BM25_TOKEN_RE = re.compile(r'[a-z0-9]+')


def bm25_tokenize(text: str) -> list[str]:
    return BM25_TOKEN_RE.findall(text.lower())


def build_bm25_index(all_chunks: list[dict]):
    state['chunk_texts'] = [c["text"] for c in all_chunks]
    state['chunk_metadata'] = [{"source": c["source"], "page": c["page"],
                                "chunk_index": c["chunk_index"], "id": c["id"],
                                "tags": c.get("tags", "")}
                               for c in all_chunks]
    tokenized = [bm25_tokenize(text) for text in state['chunk_texts']]
    state['bm25_index'] = BM25Okapi(tokenized)
    print(f"  🔍 BM25 index built with {len(tokenized)} documents")


# ── Per-file manifest (incremental ingestion) ─────────────────────────────────

DOC_MANIFEST_PATH = os.path.join(CHROMA_DIR, "doc_manifest.json")


def _file_hash(fpath: str) -> str:
    """Fast content hash for a single file."""
    h = hashlib.sha256()
    with open(fpath, "rb") as f:
        while True:
            block = f.read(1 << 16)
            if not block:
                break
            h.update(block)
    return h.hexdigest()[:16]


def _load_manifest() -> dict:
    """Load the per-file hash manifest from disk."""
    try:
        with open(DOC_MANIFEST_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_manifest(manifest: dict):
    os.makedirs(os.path.dirname(DOC_MANIFEST_PATH), exist_ok=True)
    with open(DOC_MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)


def _extract_file(fpath: str, fname: str) -> list[dict]:
    """Extract pages/items from any supported file type."""
    ext = os.path.splitext(fname)[1].lower()
    extractor = _EXTRACTOR_MAP.get(ext)
    if extractor:
        return extractor(fpath)
    print(f"  ⚠️  No extractor for {ext}: {fname}")
    return []


# ── Collection / BM25 rebuild ─────────────────────────────────────────────────

def _rebuild_bm25_from_collection(collection=None):
    """Rebuild BM25 index and chunk_index from whatever is in ChromaDB.

    If collection is provided, reads from it; otherwise uses state['collection'].
    """
    if collection is None:
        collection = state['collection']
    total = collection.count()
    if total == 0:
        build_bm25_index([])
        state['chunk_index'] = {}
        return

    # Fetch all documents from ChromaDB in batches
    all_chunks = []
    batch_size = 5000
    for offset in range(0, total, batch_size):
        result = collection.get(
            limit=batch_size, offset=offset,
            include=["documents", "metadatas"])
        for i, cid in enumerate(result["ids"]):
            meta = result["metadatas"][i]
            all_chunks.append({
                "id": cid,
                "text": result["documents"][i],
                "source": meta["source"],
                "page": meta.get("page", 0),
                "chunk_index": meta.get("chunk_index", -1),
                "tags": meta.get("tags", ""),
            })

    state['chunk_index'] = {c["id"]: c["text"] for c in all_chunks}
    build_bm25_index(all_chunks)


# ── Main ingestion entry-point ─────────────────────────────────────────────────

def ingest_documents(shadow=False):
    """Incremental ingestion: only process new/changed files, skip unchanged.
    
    If shadow=True, performs zero-downtime re-indexing:
    - Creates a copy of ChromaDB in a temp directory
    - Performs all ingestion on the copy
    - Atomically swaps the copy into place
    - Live queries continue on the old DB until swap completes
    """
    if shadow:
        return _shadow_ingest()
    return _direct_ingest()


def _shadow_ingest():
    """Zero-downtime re-indexing via copy-and-swap."""
    shadow_dir = CHROMA_DIR + ".shadow"
    
    # Clean up any previous failed shadow
    if os.path.exists(shadow_dir):
        shutil.rmtree(shadow_dir)
    
    # Copy current DB to shadow
    if os.path.exists(CHROMA_DIR):
        shutil.copytree(CHROMA_DIR, shadow_dir)
    else:
        os.makedirs(shadow_dir, exist_ok=True)
    
    # Create shadow client and collection
    shadow_client = chromadb.PersistentClient(path=shadow_dir)
    shadow_collection = shadow_client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    
    # Run ingestion on shadow collection (BM25 is built from shadow_collection here)
    count = _do_ingest(shadow_collection, shadow_dir)
    
    # Force-persist shadow data before swap: close client to flush all data
    try:
        shadow_client.close()
    except Exception:
        pass
    del shadow_collection
    del shadow_client
    import gc
    gc.collect()
    
    # Atomic swap: rename dirs
    backup_dir = CHROMA_DIR + ".old"
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)
    
    if os.path.exists(CHROMA_DIR):
        os.rename(CHROMA_DIR, backup_dir)
    os.rename(shadow_dir, CHROMA_DIR)
    
    # Re-init the live client to point to new data
    init_chroma()
    # BM25 was already built inside _do_ingest() from the shadow collection;
    # rebuild again from the swapped-in live collection to confirm consistency
    _rebuild_bm25_from_collection()
    
    # Clean up backup
    if os.path.exists(backup_dir):
        shutil.rmtree(backup_dir)
    
    print(f"  🔄 Zero-downtime swap complete — {count} chunks live")
    return count


def _direct_ingest():
    """Direct in-place ingestion (used on first startup)."""
    return _do_ingest(state['collection'], CHROMA_DIR)


def _do_ingest(collection, chroma_dir):
    """Core ingestion logic operating on a given collection."""
    manifest_path = os.path.join(chroma_dir, "doc_manifest.json")
    
    def _load_m():
        try:
            with open(manifest_path) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
    
    def _save_m(m):
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
        with open(manifest_path, "w") as f:
            json.dump(m, f, indent=2)

    manifest = _load_m()
    new_manifest = {}

    current_files = {}
    for fname in sorted(os.listdir(DOCS_DIR)):
        if fname.lower().endswith(SUPPORTED_EXTENSIONS):
            fpath = os.path.join(DOCS_DIR, fname)
            current_files[fname] = _file_hash(fpath)

    to_add = []
    to_remove = []

    for fname, fhash in current_files.items():
        old_entry = manifest.get(fname)
        old_hash = old_entry["hash"] if isinstance(old_entry, dict) else old_entry
        if old_hash != fhash:
            to_add.append(fname)
            if fname in manifest:
                to_remove.append(fname)
        new_manifest[fname] = {"hash": fhash, "tags": (old_entry.get("tags", []) if isinstance(old_entry, dict) else [])}

    for fname in manifest:
        if fname not in current_files:
            to_remove.append(fname)

    # If nothing changed and collection has data, just rebuild BM25
    if not to_add and not to_remove and collection.count() > 0:
        print("  ✅ All documents unchanged — using cached embeddings")
        _rebuild_bm25_from_collection(collection)
        state['docs_hash'] = compute_docs_hash()
        update_document_list()
        generate_document_descriptions()
        _save_m(new_manifest)
        return collection.count()

    # If collection is empty or we need a full rebuild
    if collection.count() == 0 and not manifest:
        to_add = list(current_files.keys())
        to_remove = []
        print("  📦 Fresh index — ingesting all documents")

    # Update progress tracking
    ingest_progress['active'] = True
    ingest_progress['files_total'] = len(to_add)
    ingest_progress['files_done'] = 0
    ingest_progress['chunks_processed'] = 0
    ingest_progress['started_at'] = time.time()
    ingest_progress['phase'] = 'extracting'

    # Remove chunks from changed/deleted documents
    for fname in to_remove:
        try:
            existing = collection.get(where={"source": fname})
            if existing["ids"]:
                collection.delete(ids=existing["ids"])
                print(f"  🗑️  Removed {len(existing['ids'])} cached chunks for: {fname}")
        except Exception as e:
            print(f"  ⚠️  Error removing chunks for {fname}: {e}")

    # Add chunks from new/changed documents
    total_added = 0
    for i, fname in enumerate(to_add):
        fpath = os.path.join(DOCS_DIR, fname)
        ext = os.path.splitext(fname)[1].lower()
        ingest_progress['current_file'] = fname
        ingest_progress['phase'] = 'extracting'
        print(f"  📄 Extracting ({ext}): {fname}")
        pages = _extract_file(fpath, fname)

        # Detect content type from extraction metadata
        page_types = set(p.get("_content_type", "") for p in pages if p.get("_content_type"))
        if "jira" in page_types:
            doc_ctype = "jira"
        elif "xml" in page_types:
            doc_ctype = "xml"
        else:
            doc_ctype = ext.lstrip('.')
        state['doc_content_types'][fname] = doc_ctype

        # Auto-tag the document using LLM with random chunk samples
        sample_chunks = [p["text"] for p in pages if p.get("text")]
        doc_tags = auto_tag_document(fname, sample_chunks)
        tags_str = ",".join(doc_tags)
        # Store tags and content_type in manifest for persistence
        manifest_entry = new_manifest.get(fname, {})
        if not isinstance(manifest_entry, dict):
            manifest_entry = {"hash": manifest_entry}
        manifest_entry["tags"] = doc_tags
        manifest_entry["content_type"] = doc_ctype
        new_manifest[fname] = manifest_entry
        print(f"     🏷️  Tags: {doc_tags}")

        ingest_progress['phase'] = 'chunking'
        doc_chunks = []
        for page_data in pages:
            if page_data.get("_content_type") == "jira":
                doc_chunks.extend(jira_chunk(
                    page_data["text"], source=fname, page=page_data["page"]))
            else:
                doc_chunks.extend(smart_chunk(
                    page_data["text"], source=fname, page=page_data["page"]))

        if doc_chunks:
            ingest_progress['phase'] = 'indexing'
            batch_size = 500
            for bi in range(0, len(doc_chunks), batch_size):
                batch = doc_chunks[bi:bi + batch_size]
                collection.add(
                    ids=[c["id"] for c in batch],
                    documents=[c["text"] for c in batch],
                    metadatas=[{"source": c["source"], "page": c["page"],
                                "chunk_index": c["chunk_index"],
                                "tags": tags_str} for c in batch])
            total_added += len(doc_chunks)
            ingest_progress['chunks_processed'] += len(doc_chunks)
            print(f"     → {len(doc_chunks)} chunks from {len(pages)} pages/items")

        ingest_progress['files_done'] = i + 1

    # Always rebuild BM25 from full collection
    ingest_progress['phase'] = 'building_bm25'
    _rebuild_bm25_from_collection(collection)

    state['docs_hash'] = compute_docs_hash()
    update_document_list()
    generate_document_descriptions()
    _save_m(new_manifest)

    ingest_progress['active'] = False
    ingest_progress['phase'] = 'done'

    count = collection.count()
    if to_add or to_remove:
        print(f"  ✅ Incremental update: +{total_added} chunks, "
              f"{len(to_remove)} docs refreshed, {count} total chunks")
    return count


# ── Background watcher ─────────────────────────────────────────────────────────

def check_and_reingest_if_needed():
    """Watcher callback: zero-downtime re-ingest when docs change."""
    if not state['ingest_lock'].acquire(blocking=False):
        return False
    try:
        current_hash = compute_docs_hash()
        if current_hash != state['docs_hash']:
            print("\n🔄 Documents changed — running zero-downtime update...\n")
            ingest_documents(shadow=True)
            return True
        return False
    finally:
        state['ingest_lock'].release()


def start_docs_watcher():
    interval = CFG["docs"]["check_interval_seconds"]

    def watcher():
        while True:
            time.sleep(interval)
            try:
                check_and_reingest_if_needed()
            except Exception as e:
                print(f"  ⚠️  Doc watcher error: {e}")

    t = threading.Thread(target=watcher, daemon=True)
    t.start()
    print(f"  👁️  Document watcher started (every {interval}s)")
