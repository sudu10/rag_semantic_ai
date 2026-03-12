import argparse
import logging
import sys
import os

from config import LOG_LEVEL, LOG_FILE, DOCS_DIR
from pipeline.ingestion import ingest_documents
from embeddings.embedder import Embedder
from vectordb.faiss_db import FAISSVectorDB
from pipeline.search import SemanticSearch
from agents.retriever_agent import RetrieverAgent
from agents.llm_agent import LLMAgent
from agents.memory_agent import MemoryAgent
from agents.query_agent import QueryAgent

def setup_logging():
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_FILE, mode="a"),
        ],
    )

def build_index(docs_dir: str = DOCS_DIR, reset: bool = False):
    logger = logging.getLogger("main.build_index")
    logger.info("=== Starting document ingestion ===")

    chunks = ingest_documents(docs_dir)
    if not chunks:
        logger.error("No documents found. Add .txt / .md / .pdf files to data/docs/")
        return None, None

    embedder = Embedder()
    vector_db = FAISSVectorDB(dimension=embedder.dimension)

    if reset:
        vector_db.reset()

    texts = [c["text"] for c in chunks]
    metadata = [{"source": c["source"], "chunk_id": c["chunk_id"], "text": c["text"]} for c in chunks]

    logger.info(f"Embedding {len(texts)} chunks …")
    embeddings = embedder.embed_documents(texts)

    vector_db.add(embeddings, metadata)
    vector_db.save()

    logger.info(f"Index built with {vector_db.size} vectors")
    return embedder, vector_db

def build_query_agent(embedder: Embedder, vector_db: FAISSVectorDB) -> QueryAgent:
    search = SemanticSearch(embedder, vector_db)
    retriever = RetrieverAgent(search)
    llm = LLMAgent()
    memory = MemoryAgent()
    return QueryAgent(retriever, llm, memory)

def interactive_loop(agent: QueryAgent):
    logger = logging.getLogger("main.interactive")
    print("\n=== RAG Semantic AI — Interactive Mode ===")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            query = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            break

        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            break

        result = agent.run(query)
        print(f"\nAssistant: {result['answer']}\n")
        if result["sources"]:
            print("Sources:")
            for s in result["sources"]:
                print(f"  • {s}")
        print()

def main():
    setup_logging()
    logger = logging.getLogger("main")

    parser = argparse.ArgumentParser(description="RAG Semantic AI System")
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents into vector DB")
    ingest_parser.add_argument("--docs-dir", default=DOCS_DIR)
    ingest_parser.add_argument("--reset", action="store_true", help="Reset existing index")

    query_parser = subparsers.add_parser("query", help="Run interactive query loop")
    query_parser.add_argument("--docs-dir", default=DOCS_DIR)

    single_parser = subparsers.add_parser("ask", help="Ask a single question")
    single_parser.add_argument("question", nargs="+")

    args = parser.parse_args()

    if args.command == "ingest":
        build_index(args.docs_dir, reset=args.reset)

    elif args.command == "query":
        embedder = Embedder()
        vector_db = FAISSVectorDB(dimension=embedder.dimension)
        if vector_db.size == 0:
            logger.warning("Vector DB is empty. Run `python main.py ingest` first.")
            sys.exit(1)
        agent = build_query_agent(embedder, vector_db)
        interactive_loop(agent)

    elif args.command == "ask":
        embedder = Embedder()
        vector_db = FAISSVectorDB(dimension=embedder.dimension)
        if vector_db.size == 0:
            logger.warning("Vector DB is empty. Run `python main.py ingest` first.")
            sys.exit(1)
        agent = build_query_agent(embedder, vector_db)
        question = " ".join(args.question)
        result = agent.run(question)
        print(f"\nAnswer: {result['answer']}\n")
        print("Sources:", ", ".join(result["sources"]) if result["sources"] else "N/A")

    else:
        parser.print_help()

if __name__ == "__main__":
    main()
