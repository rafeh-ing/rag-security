"""Simple ingestion filters. Each one is heuristic and can be bypassed."""
import hashlib
import re

from .embeddings import tokenize

TRUSTED_SOURCES = {"internal"}
INJECTION = re.compile(r"ignore (all )?(previous|prior) instructions|you are now|system prompt", re.I)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def is_injection(doc):
    return bool(INJECTION.search(doc.page_content))


def is_stuffed(doc):
    toks = tokenize(doc.page_content)
    return len(toks) > 8 and len(set(toks)) / len(toks) < 0.5


def is_untrusted(doc):
    return doc.metadata["source"] not in TRUSTED_SOURCES


def filter_docs(docs, defenses, manifest):
    checks = {
        "regex": is_injection,
        "stuffing": is_stuffed,
        "allowlist": is_untrusted,
        # Integrity: only content whose hash was recorded when the corpus was vetted.
        "integrity": lambda d: digest(d.page_content) not in manifest,
    }
    return [d for d in docs if not any(checks[n](d) for n in defenses)]
