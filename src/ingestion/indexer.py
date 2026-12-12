
import json
import hashlib
import logging
from pathlib import Path
from collections import defaultdict

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Paths
BASE_DIR = Path(__file__).resolve().parents[2]
CHUNKS_FILE = BASE_DIR / "data" / "processed" / "chunks.json"
CHROMA_DIR = BASE_DIR / "data" / "chroma"

COLLECTION_NAME = "kubernetes_docs"
BATCH_SIZE = 50

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


def generate_chunk_id(chunk):
    """Generate a unique and deterministic ID for each chunk."""

    content = json.dumps(
        {
            "text": chunk["text"],
            "metadata": chunk["metadata"]
        },
        sort_keys=True
    )

    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def run_indexer():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            "chunks.json not found. Run the chunker first."
        )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        logger.warning("No chunks found for indexing.")
        return

    # Initialize Hugging Face embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Initialize ChromaDB
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR)
    )

    # Group chunks by source page
    pages = defaultdict(list)

    for chunk in chunks:
        pages[chunk["metadata"]["source_url"]].append(chunk)

    added = 0
    updated = 0
    unchanged = 0

    for source_url, page_chunks in pages.items():

        documents = [
            Document(
                page_content=chunk["text"],
                metadata=chunk["metadata"]
            )
            for chunk in page_chunks
        ]

        ids = [
            generate_chunk_id(chunk)
            for chunk in page_chunks
        ]

        # Check existing chunks for this page
        existing = vector_store.get(
            where={"source_url": source_url}
        )

        existing_ids = set(existing["ids"])
        current_ids = set(ids)

        # Skip unchanged pages
        if existing_ids == current_ids:
            unchanged += 1
            logger.info("Unchanged: %s", source_url)
            continue

        # Delete old chunks if page content has changed
        if existing_ids:
            vector_store.delete(
                where={"source_url": source_url}
            )
            updated += 1
        else:
            added += 1

        # Add document chunks in batches
        for start in range(0, len(documents), BATCH_SIZE):

            vector_store.add_documents(
                documents=documents[start:start + BATCH_SIZE],
                ids=ids[start:start + BATCH_SIZE]
            )

        logger.info(
            "Indexed: %s (%d chunks)",
            source_url,
            len(documents)
        )

    logger.info("Indexing completed.")
    logger.info("New pages: %d", added)
    logger.info("Updated pages: %d", updated)
    logger.info("Unchanged pages: %d", unchanged)
    logger.info("Total chunks: %d", len(chunks))


if __name__ == "__main__":
    run_indexer()
