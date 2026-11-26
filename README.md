# RAG Document Assistant

Ask questions about your own text documents. The assistant finds the most relevant passages, then asks an LLM to answer using only those passages and to cite the source document.

**Stack:** Python, `sentence-transformers` (all-MiniLM-L6-v2, runs locally), Qdrant (in-memory), Groq LLM API.

## How it works

1. `src/rag_pipeline.py` loads `.txt` files from `data/` and splits them into overlapping word chunks.
2. `src/embed.py` turns each chunk into a 384-number vector.
3. `src/vector_store.py` stores the vectors in Qdrant and finds the closest ones to a question.
4. `src/llm.py` sends the question and the retrieved chunks to the LLM, which answers with citations.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then put your Groq API key in .env
python make_sample_data.py       # creates data/ with 15 sample documents
```

## Run

```bash
python main.py "How long does shipping take?"   # one question
python main.py                                   # interactive mode
python main.py --data my_docs                    # use your own folder of .txt files
```

The first run downloads the embedding model (about 90 MB), so it is slower.

## Test

```bash
python -m pytest
```

`tests/test_llm.py` and `tests/test_rag_pipeline.py` run offline with fakes and need no API key. `tests/test_embed.py` loads the real embedding model, so it needs an internet connection the first time.

## Docker

```bash
docker compose build
docker compose run --rm app
```

Put your key in `.env` first. The image uses CPU-only PyTorch to stay small.

## Project layout

```
main.py                 command-line app
make_sample_data.py     creates sample documents in data/
src/                    embed, vector store, LLM client, RAG pipeline
tests/                  pytest tests
experiments/            small scripts for trying embeddings and LLM settings
```

## Next steps

- Build an evaluation set of questions with known answers and measure retrieval hit rate and answer correctness.
- Try hybrid search (BM25 + vectors) and a reranker, and compare against the baseline.
- Add a FastAPI endpoint and a Streamlit demo.
