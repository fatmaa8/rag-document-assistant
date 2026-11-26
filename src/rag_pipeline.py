from pathlib import Path
from typing import Callable

from src.vector_store import VectorStore

SYSTEM_PROMPT = (
    "You answer questions using only the context provided. "
    "Cite the document name in square brackets after each fact, like [refund_policy]. "
    "If the answer is not in the context, say: I don't know based on the documents."
)


def load_documents(folder: str | Path = "data") -> dict[str, str]:
    """Read every .txt file in a folder. Returns {document name: text}."""
    folder = Path(folder)
    files = sorted(folder.glob("*.txt")) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(
            f"No .txt documents found in '{folder}'. "
            "Run `python make_sample_data.py` or put your own .txt files there."
        )
    return {f.stem: f.read_text(encoding="utf-8") for f in files}


def chunk_text(text: str, max_words: int = 120, overlap: int = 20) -> list[str]:
    """Split text into word-based chunks that overlap a little."""
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")

    words = text.split()
    if not words:
        return []

    step = max_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


class RAGPipeline:
    """Retrieve relevant chunks, then ask the LLM to answer from them.

    ``embed_fn`` and ``llm_fn`` are passed in, so tests can use fakes and the
    pipeline never needs a model download or an API key to be imported.
    """

    def __init__(
        self,
        embed_fn: Callable[[list[str]], list[list[float]]],
        llm_fn: Callable[..., str],
        store: VectorStore,
        k: int = 3,
    ):
        self.embed_fn = embed_fn
        self.llm_fn = llm_fn
        self.store = store
        self.k = k

    def index(self, docs: dict[str, str], max_words: int = 120, overlap: int = 20) -> int:
        """Chunk, embed and store the documents. Returns the number of chunks."""
        self.store.reset()
        texts, payloads = [], []
        for name, text in docs.items():
            for number, chunk in enumerate(chunk_text(text, max_words, overlap)):
                texts.append(chunk)
                payloads.append({"doc": name, "chunk": number, "text": chunk})

        if not texts:
            return 0
        return self.store.add(self.embed_fn(texts), payloads)

    def retrieve(self, question: str) -> list[dict]:
        query_vector = self.embed_fn([question])[0]
        return self.store.search(query_vector, k=self.k)

    def ask(self, question: str) -> dict:
        """Answer a question. Returns {"answer": str, "sources": [chunk dicts]}."""
        sources = self.retrieve(question)
        context = "\n\n".join(f"[{s['doc']}] {s['text']}" for s in sources)
        prompt = f"Context:\n{context}\n\nQuestion: {question}"
        answer = self.llm_fn(prompt, system_prompt=SYSTEM_PROMPT)
        return {"answer": answer, "sources": sources}
