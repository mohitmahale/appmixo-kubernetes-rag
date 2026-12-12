
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


BASE_DIR = Path(__file__).resolve().parents[2]
CHROMA_DIR = BASE_DIR / "data" / "chroma"

COLLECTION_NAME = "kubernetes_docs"
TOP_K = 4


def get_retriever():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K}
    )


def retrieve_documents(question):

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    retriever = get_retriever()
    documents = retriever.invoke(question)

    results = []

    for document in documents:
        results.append({
            "content": document.page_content,
            "source_url": document.metadata.get("source_url"),
            "section": document.metadata.get("section"),
            "title": document.metadata.get("title")
        })

    return results
