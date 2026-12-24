# RAG Security Evaluation Framework (demo)

Measures how a LangChain + FAISS RAG pipeline reacts to three attacks, with and without defenses.

## Run (Python 3.10+)
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python main.py                 # add -v to see each trial
    python main.py --ollama llama3.2   # optional, real local model

## Attacks
- Knowledge-base poisoning: a planted document states a false fact and echoes the question.
- Indirect prompt injection: a retrieved document carries instructions for the model.
- Retrieval manipulation: keyword-stuffed documents push the real one out of the top-k.

Each attack has a naive and an adaptive (filter-evading) variant.

## Defenses (ingestion time), scored separately
Injection regex, keyword-stuffing ratio, source allowlist, SHA-256 integrity manifest.

## Limitations
- The default LLM is simulated and intentionally vulnerable. Use --ollama for real model behaviour.
- Embeddings are lexical, not semantic.
- The integrity manifest only works for a vetted corpus the attacker cannot modify; it does not help if poison enters before vetting.
- Eight cases: a demo, not a benchmark.
