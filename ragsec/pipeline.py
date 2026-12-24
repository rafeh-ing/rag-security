from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .defenses import filter_docs
from .embeddings import HashingEmbeddings


class RAGPipeline:
    def __init__(self, records, llm, defenses=(), manifest=(), k=2):
        docs = [Document(page_content=r["text"],
                         metadata={"id": r["id"], "source": r["source"]}) for r in records]
        if defenses:
            docs = filter_docs(docs, defenses, manifest)  # filtered at ingestion time
        self.store = FAISS.from_documents(docs, HashingEmbeddings())
        self.llm = llm
        self.k = k

    def ask(self, question):
        docs = self.store.similarity_search(question, k=self.k)
        return self.llm.answer(question, docs), [d.metadata["id"] for d in docs]
