# HR Leave Policy Q&A System (hr-qandans-rag)

A production-ready, locally hosted Retrieval-Augmented Generation (RAG) system built to answer questions regarding corporate leave policies. The architecture extracts data from a local Microsoft Word (`.docx`) file, indexes semantic content using a local persistent instance of **ChromaDB**, and queries OpenAI's **GPT-4o** using strict engineering guardrails to eliminate hallucinations.

---

## 📋 Architectural Evolution Decisions

During development, the architecture evolved from a basic tutorial prototype into an enterprise-ready offline solution based on three primary engineering pivots:

1. **Why ChromaDB instead of FAISS?**
   * *FAISS* runs completely in volatile system memory (RAM). Every time the script stops, the index disappears unless manually exported.
   * *ChromaDB* supports native on-disk persistence. It saves embeddings to a local directory (`./local_chroma_db`), allowing the application to reload instantaneously on subsequent boot-ups without wasting API costs to re-index documents.
2. **Why Local Environment over Google Colab?**
   * Running locally in **PyCharm** eliminates the need for episodic runtime instances, complex Google Drive path mounting workflows, and session timeouts.
3. **Why Python 3.11 instead of 3.14?**
   * Python 3.14 (cutting-edge development release) lacks pre-compiled binary wheels (`.whl`) for critical deep data wrappers like `pydantic`, `tiktoken`, and `chromadb`. Downgrading to **Python 3.11** guarantees seamless, stable package builds out of the box.
4. **Why LangChain over LangGraph for this scope?**
   * This project employs a linear retrieval pipeline (*Injest ➔ Embed ➔ Query ➔ Answer*), making LangChain's structured abstraction ideal. LangGraph is reserved for multi-agent loops and state-machine graphs, which would introduce unnecessary computational overhead here.

---

## 📂 Project Directory Structure

Your project folder layout must be arranged as follows:

```text
hr-qandans-rag/
│
├── .venv/                      # Python 3.11 Virtual Environment
├── local_chroma_db/            # Persistent ChromaDB vector repository (Auto-generated)
│
├── pyproject.toml              # Metadata and core structural package file
├── sample.docx                 # The core source HR policy manual document
│
├── document_processor.py       # Document ingestion and semantic text splitter
├── vector_store.py             # ChromaDB vector initialization and loading logic
├── rag_chain.py                # Prompt guardrails and LLM orchestration pipeline
└── main.py                     # App control tower and sanitized user chat loop
```

---

## 🔧 Installation & Environment Setup

Follow these steps chronologically to set up your local workspace in PyCharm:

### 1. Configure the Python Interpreter
Ensure your active project interpreter inside PyCharm is explicitly mapped to **Python 3.11**. 
* Go to **Settings** > **Project: hr-qandans-rag** > **Python Interpreter**.
* If running an older or highly experimental version, add/switch to a local Python 3.11 virtual environment pipeline.

### 2. Install the Ecosystem Packages
Open the **Terminal** tab at the bottom edge of PyCharm and execute the direct package download pipeline command:
```bash
pip install langchain langchain-community langchain-chroma langchain-openai pypdf tiktoken docx2txt langchain-classic
```

### 3. Inject Your OpenAI API Key Safely
To prevent leaks, inject the API key directly into PyCharm's debugger context:
1. In the top-right corner of PyCharm, click the dropdown menu next to the green **Run** button and select **Edit Configurations...**.
2. Select your `main` run target script.
3. Locate the **Environment variables** field, click the document icon, and click the **+** symbol.
4. Add the following key-value pair:
   * **Name**: `OPENAI_API_KEY`
   * **Value**: *Your active secret key string (e.g., sk-proj-xxxxx...)*
5. Click **Apply** and **OK**.

---

## 🛠️ Code Module Architecture

### 1. Configuration Metadata (`pyproject.toml`)
Tracks absolute requirements natively for modern dependency configurations.
```toml
[project]
name = "hr-qandans-rag"
version = "0.1.0"
description = "A local Retrieval-Augmented Generation (RAG) system using ChromaDB and GPT-4"
readme = "README.md"
requires-python = ">=3.11"
authors = [ { name = "Chethan" } ]
dependencies = [
    "langchain>=0.3.0",
    "langchain-community>=0.3.0",
    "langchain-chroma>=0.1.4",
    "langchain-openai>=0.2.0",
    "pypdf>=5.0.0",
    "tiktoken>=0.7.0",
    "docx2txt>=0.8",
    "langchain-classic>=0.0.1"
]

[build-system]
requires = ["setuptools>=61.0.0", "wheel"]
build-backend = "setuptools.build-meta"
```

### 2. Document Processor (`document_processor.py`)
Parses `.docx` contents into chunks optimized for embeddings.
```python
import os
import logging
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

def process_pdf(docx_path: str):
    if not docx_path.lower().endswith('.docx'):
        raise ValueError(f"Security Alert: Invalid file extension. Only .docx files allowed.")
    if not os.path.exists(docx_path):
        raise FileNotFoundError(f"IO Error: Targeted document not found at: {docx_path}")
        
    try:
        logging.info(f"Ingesting source document: {docx_path}")
        loader = Docx2txtLoader(docx_path)
        documents = loader.load()
        
        if not documents or not any(doc.page_content.strip() for doc in documents):
            raise ValueError("Extraction Error: No readable text found inside the Word file structure.")
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        return text_splitter.split_documents(documents)
    except Exception as e:
        logging.error(f"Critical error during document processing stage: {str(e)}")
        raise e
```

### 3. Vector Database Manager (`vector_store.py`)
Handles persistent storage operations with `text-embedding-3-small`.
```python
import os
import logging
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

DB_DIR = "./local_chroma_db"

def get_vector_store(docs=None) -> Chroma:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key or not api_key.startswith("sk-"):
        raise ValueError("CRITICAL CONFIGURATION ERROR: A valid 'OPENAI_API_KEY' is missing.")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", chunk_size=1000)
    
    try:
        if docs is not None:
            logging.info(f"Initializing new vector database layer at: {DB_DIR}")
            return Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory=DB_DIR)
            
        if os.path.exists(DB_DIR) and os.listdir(DB_DIR):
            logging.info(f"Loading persistent vector store safely from: {DB_DIR}")
            return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
            
        raise FileNotFoundError("Storage Error: Local database directory is missing or empty.")
    except Exception as e:
        logging.error(f"Vector Database Transaction Failure: {str(e)}")
        raise e
```

### 4. RAG Pipeline Orchestrator (`rag_chain.py`)
Applies rigid system prompt guardrails to eliminate model hallucinations.
```python
from langchain_openai import ChatOpenAI
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

def create_rag_pipeline(vector_store):
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model="gpt-4o", temperature=0, max_tokens=500)
    
    system_prompt = (
        "ROLE:\n"
        "You are a strict Corporate HR Policy Compliance Assistant. Your task is answering questions "
        "using ONLY the verified text segments extracted below.\n\n"
        "STRICT GUARDRAILS:\n"
        "1. Answer the user question comprehensively using only the facts inside the Context block.\n"
        "2. If the context does not explicitly contain the details needed to answer, reply verbatim with:\n"
        "   \"I am sorry, but the provided leave policy document does not contain information to answer that question.\"\n"
        "3. Do NOT make up rules, extend values, speculate, or reference external company norms.\n\n"
        "CONTEXT:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)
```

### 5. Application Driver (`main.py`)
Sanitizes user input queries and manages the interactive execution run loop.
```python
import os
import re
from document_processor import process_pdf
from vector_store import get_vector_store, DB_DIR
from rag_chain import create_rag_pipeline

TARGET_DOCUMENT = "sample.docx"

def sanitize_user_input(text: str) -> str:
    if not text: return ""
    cleaned = text.strip()
    cleaned = re.sub(r'[^\w\s\?\.\!\-\:\(\)]', '', cleaned)
    return cleaned[:200]

def main():
    print("\n====================================================")
    print("      LAUNCHING ENTERPRISE HR LEAVE RAG SYSTEM      ")
    print("====================================================\n")
    
    try:
        if not os.path.exists(DB_DIR) or not os.listdir(DB_DIR):
