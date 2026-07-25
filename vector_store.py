import os
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

DB_DIR = "./local_chroma_db"

def get_vector_store(docs=None) -> Chroma:
    """Initializes or loads a local persistent ChromaDB instance."""
    # Ensure OpenAI API Key is available
    if not os.environ.get("OPENAI_API_KEY"):
        raise ValueError("CRITICAL: OPENAI_API_KEY environment variable is missing.")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Scenario A: Build a brand new database from newly processed documents
    if docs is not None:
        print(f"-> Building new ChromaDB vector index at: {DB_DIR}...")
        return Chroma.from_documents(
            documents=docs,
            embedding=embeddings,
            persist_directory=DB_DIR
        )

    # Scenario B: Dynamically reload an existing database from disk
    if os.path.exists(DB_DIR):
        print(f"-> Loading existing ChromaDB index from: {DB_DIR}...")
        return Chroma(
            persist_directory=DB_DIR,
            embedding_function=embeddings
        )

    raise ValueError("No existing database found on disk, and no documents were provided to build a new one.")
