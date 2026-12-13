"""Create a retriever over the persistent Chroma handbook index."""

from pathlib import Path

from langchain_core.retrievers import BaseRetriever

from hr_assist_lg_proj.config.settings import RETRIEVER_K
from hr_assist_lg_proj.retrieval.vector_store import build_vector_store


def build_retriever(handbook_path: Path | None = None) -> BaseRetriever:
    """Load or build the persistent handbook index and expose its retriever."""
    vector_store = build_vector_store(handbook_path)
    return vector_store.as_retriever(search_kwargs={"k": RETRIEVER_K})
