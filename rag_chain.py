from langchain_openai import ChatOpenAI
# CHANGE THESE LINES: Route the imports through langchain_classic
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate


def create_rag_pipeline(vector_store):
    """Builds the retrieval chain combining the ChromaDB retriever and GPT-4o."""
    # Configure ChromaDB to act as the retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # Define the foundational LLM
    llm = ChatOpenAI(model="gpt-4o", temperature=0)

    # Build a prompt template that enforces strict contextual answering
    system_prompt = (
        "You are an expert assistant designed to answer questions using provided documents.\n"
        "Use the following pieces of retrieved context to answer the question.\n"
        "If you do not know the answer based on the context, state that you do not know.\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # Stitch the prompt, model, and database retriever together
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, question_answer_chain)
