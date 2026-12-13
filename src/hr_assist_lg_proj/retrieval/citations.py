"""Format retrieved handbook passages with source references."""

from langchain_core.documents import Document


def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents with handbook page citations."""
    formatted_docs = []
    for doc in docs:
        page = doc.metadata.get("page")
        source = "Employee Handbook"
        if isinstance(page, int):
            source += f", page {page + 1}"
        formatted_docs.append(f"[{source}]\n{doc.page_content}")
    return "\n\n".join(formatted_docs)
