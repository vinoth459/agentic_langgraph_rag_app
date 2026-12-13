"""Tests for persistent handbook vector indexing."""

import gc
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from chromadb.api.shared_system_client import SharedSystemClient
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from hr_assist_lg_proj.retrieval.vector_store import (
    build_vector_store,
    inspect_vector_store,
)


class CountingEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.document_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        return [[float(index), float(len(text))] for index, text in enumerate(texts)]

    def embed_query(self, text: str) -> list[float]:
        return [0.0, float(len(text))]


class VectorStoreTests(unittest.TestCase):
    def test_persistent_index_is_reused_and_invalidated_for_changed_handbook(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            handbook_path = root / "handbook.pdf"
            handbook_path.write_bytes(b"test handbook")
            documents = [
                Document(
                    page_content="Employees may request annual leave.",
                    metadata={"page": 0},
                )
            ]
            updated_documents = [
                Document(
                    page_content="Employees may request sick leave.",
                    metadata={"page": 1},
                )
            ]
            embeddings = CountingEmbeddings()

            def build_index() -> list[str]:
                with (
                    patch(
                        "hr_assist_lg_proj.retrieval.vector_store.CHROMA_DB_PATH",
                        root / "chroma",
                    ),
                    patch(
                        "hr_assist_lg_proj.retrieval.vector_store.load_handbook",
                        return_value=documents,
                    ),
                    patch(
                        "hr_assist_lg_proj.retrieval.vector_store.create_embeddings",
                        return_value=embeddings,
                    ),
                ):
                    store = build_vector_store(handbook_path)
                    return store.get()["ids"]

            try:
                first_ids = build_index()
                self.assertEqual(embeddings.document_calls, 1)
                with patch(
                    "hr_assist_lg_proj.retrieval.vector_store.CHROMA_DB_PATH",
                    root / "chroma",
                ):
                    inspection = inspect_vector_store(handbook_path)
                self.assertEqual(inspection["count"], 1)
                self.assertEqual(
                    inspection["records"][0]["document"],
                    "Employees may request annual leave.",
                )
                self.assertEqual(
                    inspection["records"][0]["metadata"],
                    {"page": 0},
                )

                SharedSystemClient.clear_system_cache()
                gc.collect()
                second_ids = build_index()
                self.assertEqual(second_ids, first_ids)
                self.assertEqual(embeddings.document_calls, 1)

                handbook_path.write_bytes(b"updated handbook")
                documents = updated_documents
                SharedSystemClient.clear_system_cache()
                gc.collect()
                updated_ids = build_index()
                self.assertNotEqual(updated_ids, first_ids)
                self.assertEqual(embeddings.document_calls, 2)
            finally:
                SharedSystemClient.clear_system_cache()
                gc.collect()


if __name__ == "__main__":
    unittest.main()
