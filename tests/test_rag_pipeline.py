import math
import zlib

import pytest

from src.rag_pipeline import SYSTEM_PROMPT, RAGPipeline, chunk_text, load_documents
from src.vector_store import VectorStore

DIM = 64


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Offline stand-in for the real model: hashed bag of words, normalized."""
    vectors = []
    for text in texts:
        vector = [0.0] * DIM
        for word in text.lower().replace("?", "").replace(".", "").split():
            vector[zlib.crc32(word.encode()) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        vectors.append([x / norm for x in vector])
    return vectors


DOCS = {
    "password_reset": "To reset your password click forgot password on the login page.",
    "refund_policy": "You can return any item within 30 days for a full refund.",
    "shipping_times": "Standard shipping takes 3 to 5 business days.",
}


def make_pipeline(llm_fn=None, k=2):
    llm_fn = llm_fn or (lambda prompt, system_prompt=None: "fake answer")
    return RAGPipeline(fake_embed, llm_fn, VectorStore(dim=DIM), k=k)


def test_chunk_text_overlaps_and_covers_everything():
    text = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(text, max_words=10, overlap=2)

    assert chunks[0].split()[:2] == ["w0", "w1"]
    assert chunks[1].split()[0] == "w8"  # overlap of 2 words with the first chunk
    assert chunks[-1].split()[-1] == "w24"  # nothing is cut off at the end


def test_chunk_text_edge_cases():
    assert chunk_text("") == []
    assert chunk_text("short text") == ["short text"]
    with pytest.raises(ValueError):
        chunk_text("a b c", max_words=5, overlap=5)


def test_load_documents(tmp_path):
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    assert load_documents(tmp_path) == {"a": "hello"}


def test_load_documents_missing_folder_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make_sample_data"):
        load_documents(tmp_path / "nope")


def test_index_and_retrieve_finds_the_right_document():
    pipeline = make_pipeline()
    assert pipeline.index(DOCS) == 3

    top = pipeline.retrieve("How do I reset my password?")
    assert top[0]["doc"] == "password_reset"
    assert "score" in top[0]


def test_ask_sends_context_and_system_prompt_to_llm():
    calls = {}

    def llm(prompt, system_prompt=None):
        calls["prompt"] = prompt
        calls["system"] = system_prompt
        return "Click forgot password. [password_reset]"

    pipeline = make_pipeline(llm_fn=llm)
    pipeline.index(DOCS)
    result = pipeline.ask("How do I reset my password?")

    assert result["answer"].startswith("Click forgot password")
    assert result["sources"][0]["doc"] == "password_reset"
    assert "[password_reset]" in calls["prompt"]
    assert "Question: How do I reset my password?" in calls["prompt"]
    assert calls["system"] == SYSTEM_PROMPT


def test_reindexing_replaces_old_chunks():
    pipeline = make_pipeline()
    pipeline.index(DOCS)
    pipeline.index({"only": "one single document here"})
    assert pipeline.store.count() == 1
