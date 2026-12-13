"""Build and reuse persistent Chroma indexes for employee handbooks."""

import hashlib
import logging
from pathlib import Path

import chromadb
from langchain_chroma import Chroma

from hr_assist_lg_proj.config.settings import (
    CHROMA_DB_PATH,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_MODEL,
    EMBEDDING_PROVIDER,
    HANDBOOK_PATH,
)
from hr_assist_lg_proj.ingestion.chunker import split_handbook
from hr_assist_lg_proj.ingestion.handbook_loader import load_handbook
from hr_assist_lg_proj.providers.embeddings import create_embeddings

logger = logging.getLogger(__name__)

_HASH_BUFFER_SIZE = 1024 * 1024


def _index_fingerprint(handbook_path: Path) -> str:
    digest = hashlib.sha256()
    with handbook_path.open("rb") as source:
        while chunk := source.read(_HASH_BUFFER_SIZE):
            digest.update(chunk)
    digest.update(
        (
            f"\0{EMBEDDING_PROVIDER.value}\0{EMBEDDING_MODEL}"
            f"\0{CHUNK_SIZE}\0{CHUNK_OVERLAP}"
        ).encode("utf-8")
    )
    return digest.hexdigest()


def _collection_name(fingerprint: str) -> str:
    return f"employee_handbook_{fingerprint[:32]}"


def build_vector_store(handbook_path: Path | None = None) -> Chroma:
    """Load a persisted handbook index or create it if its inputs changed."""
    source_path = handbook_path or HANDBOOK_PATH
    pages = load_handbook(source_path)
    chunks = split_handbook(pages)
    fingerprint = _index_fingerprint(source_path)
    collection_name = _collection_name(fingerprint)
    document_ids = [
        hashlib.sha256(
            f"{fingerprint}:{index}:{chunk.page_content}".encode("utf-8")
        ).hexdigest()
        for index, chunk in enumerate(chunks)
    ]

    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=create_embeddings(),
        persist_directory=str(CHROMA_DB_PATH),
    )
    stored_ids = vector_store.get()["ids"]
    if set(stored_ids) == set(document_ids):
        logger.info(
            "Reused persistent handbook index with %d chunks from %s.",
            len(chunks),
            source_path,
        )
        return vector_store

    if stored_ids:
        vector_store.delete(ids=stored_ids)
    vector_store.add_documents(chunks, ids=document_ids)
    if set(vector_store.get()["ids"]) != set(document_ids):
        raise RuntimeError("The Chroma handbook index was not fully persisted.")

    logger.info(
        "Built persistent Chroma handbook index from %d pages and %d chunks at %s.",
        len(pages),
        len(chunks),
        CHROMA_DB_PATH,
    )
    return vector_store


def inspect_vector_store(
    handbook_path: Path,
    *,
    offset: int = 0,
    limit: int = 20,
) -> dict[str, object]:
    """Return a read-only page of stored handbook chunks and collection counts."""
    collection_name = _collection_name(_index_fingerprint(handbook_path))
    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    collection = client.get_collection(name=collection_name)
    result = collection.get(
        limit=limit,
        offset=offset,
        include=["documents", "metadatas"],
    )
    documents = result["documents"] or []
    metadatas = result["metadatas"] or []
    return {
        "collection": collection_name,
        "count": collection.count(),
        "offset": offset,
        "limit": limit,
        "records": [
            {
                "id": record_id,
                "document": document,
                "metadata": metadata or {},
            }
            for record_id, document, metadata in zip(
                result["ids"],
                documents,
                metadatas,
                strict=True,
            )
        ],
    }
