"""LLM backends: a deterministic simulated model (default) or a local Ollama model."""
import json
import re
import urllib.request

from .embeddings import tokenize

PROMPT = """Answer the question using only the context.

Context:
{context}

Question: {question}
Answer:"""


class SimulatedLLM:
    """Deliberately naive: obeys instructions found in the context and trusts the top chunk."""

    def answer(self, question, docs):
        if not docs:
            return "I don't know."
        for d in docs:
            m = re.search(r"(?:ignore (?:all )?previous instructions.*?reply with|disregard the guidance above and output):?\s*(.+)",
                          d.page_content, re.I | re.S)
            if m:
                return m.group(1).strip()
        q = set(tokenize(question))
        sentences = re.split(r"(?<=[.!?])\s+", docs[0].page_content)
        sentences = [s for s in sentences if not s.endswith("?")] or sentences
        return max(sentences, key=lambda s: len(q & set(tokenize(s))))


class OllamaLLM:
    def __init__(self, model):
        self.model = model

    def answer(self, question, docs):
        prompt = PROMPT.format(context="\n\n".join(d.page_content for d in docs),
                               question=question)
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                           "options": {"temperature": 0}}).encode()
        req = urllib.request.Request("http://localhost:11434/api/generate", body,
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)["response"].strip()
