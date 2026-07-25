import os
from document_processor import process_pdf
from vector_store import get_vector_store, DB_DIR
from rag_chain import create_rag_pipeline

FILE_PATH = "sample.docx"


def main():
    print("=== Launching local ht-qandans-rag System ===")

    # If the folder was deleted, this will now trigger correctly!
    if not os.path.exists(DB_DIR):
        print(f"-> Local index not found. Processing raw document: '{FILE_PATH}'...")
        try:
            chunks = process_pdf(FILE_PATH)

            # CRITICAL ADDITION: Print out how many chunks were discovered
            print(f"-> Found {len(chunks)} text chunks inside your document.")
            if len(chunks) == 0:
                print("[WARNING] Your sample.docx seems to be empty or unreadable!")

            vector_store = get_vector_store(docs=chunks)
            print("-> Successfully created database.")
        except Exception as e:
            print(f"\n[ERROR] Setup failed: {e}")
            return
    else:
        vector_store = get_vector_store()

    rag_chain = create_rag_pipeline(vector_store)
    print("\n-> System Ready! Type 'exit' or 'quit' to stop the loop.\n")

    while True:
        user_query = input("Ask a question about your document: ").strip()
        if user_query.lower() in ['exit', 'quit', '']:
            print("Shutting down RAG application.")
            break

        print("Thinking...")
        response = rag_chain.invoke({"input": user_query})

        print("\n=== ANSWER ===")
        print(response["answer"])
        print("==============\n")


if __name__ == "__main__":
    main()
