"""Split handbook pages into retrieval-sized text chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from hr_assist_lg_proj.config.settings import CHUNK_OVERLAP, CHUNK_SIZE


def split_handbook(documents: list[Document]) -> list[Document]:
    """Split loaded handbook pages while retaining their page metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No text could be extracted from the Employee Handbook.")
    return chunks
