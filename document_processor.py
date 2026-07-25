import os
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


def process_pdf(docx_path: str):
    """Loads a DOCX file and splits it into manageable text chunks."""
    # We kept the function name process_pdf so your main.py doesn't break!
    if not os.path.exists(docx_path):
        raise FileNotFoundError(f"Word document file not found at: {docx_path}")

    # Load the DOCX Word file instead of a PDF
    loader = Docx2txtLoader(docx_path)
    documents = loader.load()

    # Split text into optimized chunks for embeddings
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return text_splitter.split_documents(documents)
