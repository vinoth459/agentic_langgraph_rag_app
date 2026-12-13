"""Load the configured employee handbook PDF."""

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

from hr_assist_lg_proj.config.settings import HANDBOOK_PATH


def load_handbook(handbook_path: Path | None = None) -> list[Document]:
    """Read handbook pages as LangChain documents."""
    source_path = handbook_path or HANDBOOK_PATH
    if not source_path.is_file():
        raise FileNotFoundError(f"Employee Handbook not found at {source_path}.")

    documents = PyPDFLoader(str(source_path)).load()
    if not documents:
        raise ValueError(f"No readable pages were found in {source_path}.")
    return documents
