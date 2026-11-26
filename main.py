import argparse

from src.rag_pipeline import RAGPipeline, load_documents


def build_pipeline(data_dir: str) -> RAGPipeline:
    # Imported here so `python main.py --help` is instant and does not load the model.
    from src.embed import EMBEDDING_DIM, embed
    from src.llm import generate_answer
    from src.vector_store import VectorStore

    pipeline = RAGPipeline(embed, generate_answer, VectorStore(dim=EMBEDDING_DIM))
    chunks = pipeline.index(load_documents(data_dir))
    print(f"Indexed {chunks} chunks from '{data_dir}'.")
    return pipeline


def print_result(result: dict) -> None:
    print("\nAnswer:")
    print(result["answer"])
    print("\nSources:")
    for source in result["sources"]:
        print(f"  - {source['doc']} (score {source['score']:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about your documents.")
    parser.add_argument("question", nargs="?", help="Question to ask. Omit for interactive mode.")
    parser.add_argument("--data", default="data", help="Folder with .txt documents (default: data)")
    args = parser.parse_args()

    pipeline = build_pipeline(args.data)

    if args.question:
        print_result(pipeline.ask(args.question))
        return

    print("Ask a question (empty line to quit).")
    while True:
        question = input("\n> ").strip()
        if not question:
            break
        print_result(pipeline.ask(question))


if __name__ == "__main__":
    main()
