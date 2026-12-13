"""Tests for authenticated web access and durable conversation storage."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.callbacks.manager import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableLambda

from hr_assist_lg_proj.enums.model_provider import ModelProvider
from hr_assist_lg_proj.providers.chat import create_chat_model
from hr_assist_lg_proj.web.app import create_app
from hr_assist_lg_proj.web.repository import ConversationRepository


class EmptyRetriever(BaseRetriever):
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        del query, run_manager
        return []


class OutOfScopeModel(FakeListChatModel):
    def with_structured_output(self, schema, **kwargs):
        del schema, kwargs
        return RunnableLambda(
            lambda _: {"route": "out_of_scope", "reason": "Test route"}
        )

    def bind_tools(self, tools, **kwargs):
        del tools, kwargs
        return self


class WebAppTests(unittest.TestCase):
    def test_chat_provider_can_be_selected_without_calling_the_provider(self) -> None:
        with (
            patch("hr_assist_lg_proj.providers.chat.GOOGLE_API_KEY", "test-key"),
            patch(
                "hr_assist_lg_proj.providers.chat.LLM_PROVIDER",
                ModelProvider.OPENAI,
            ),
            patch(
                "hr_assist_lg_proj.providers.chat.LLM_MODEL",
                "test-openai-model",
            ),
            patch(
                "hr_assist_lg_proj.providers.chat.ChatGoogleGenerativeAI"
            ) as gemini_factory,
        ):
            create_chat_model(ModelProvider.GEMINI)

        self.assertEqual(
            gemini_factory.call_args.kwargs["model"],
            "gemini-2.5-flash",
        )

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.database_path = self.root / "assistant.sqlite3"
        self.processed_dir = self.root / "processed"
        self.handbook_path = self.root / "initial.pdf"
        self.handbook_path.write_bytes(b"%PDF-test")
        self.indexed_paths: list[Path] = []

        def index_builder(path: Path) -> BaseRetriever:
            self.indexed_paths.append(path)
            return EmptyRetriever()

        self.app = create_app(
            database_path=self.database_path,
            processed_dir=self.processed_dir,
            handbook_path=self.handbook_path,
            index_builder=index_builder,
            session_secret="test-session-secret",
        )
        self.client_context = TestClient(self.app)
        self.client = self.client_context.__enter__()
        self.accounts_patcher = patch(
            "hr_assist_lg_proj.web.auth._ACCOUNTS",
            (
                ("test-admin", "test-admin", "admin"),
                ("test-user", "test-user", "user"),
            ),
        )
        self.accounts_patcher.start()

    def tearDown(self) -> None:
        self.accounts_patcher.stop()
        self.client_context.__exit__(None, None, None)
        self.temp_dir.cleanup()

    def login(self, username: str, password: str) -> str:
        csrf_token = self.client.get("/api/session").json()["csrf_token"]
        response = self.client.post(
            "/api/login",
            json={"username": username, "password": password},
            headers={"x-csrf-token": csrf_token},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["csrf_token"]

    def test_admin_upload_archives_file_and_replaces_active_index(self) -> None:
        csrf_token = self.login("test-admin", "test-admin")
        for _ in range(2):
            response = self.client.post(
                "/api/admin/upload",
                files={
                    "file": (
                        "employee handbook.pdf",
                        b"%PDF-1.4\nminimal test fixture",
                        "application/pdf",
                    )
                },
                headers={"x-csrf-token": csrf_token},
            )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["refreshed"])

        self.assertEqual(len(self.indexed_paths), 3)
        archived_uploads = list(self.processed_dir.glob("*.pdf"))
        self.assertEqual(len(archived_uploads), 2)
        active_path_value = ConversationRepository(
            self.database_path
        ).get_active_handbook_path()
        if active_path_value is None:
            self.fail("The active uploaded handbook path was not persisted.")
        active_path = Path(active_path_value)
        self.assertIn(active_path, archived_uploads)
        self.assertTrue(active_path.is_file())

    def test_user_cannot_access_admin_upload_or_summary(self) -> None:
        csrf_token = self.login("test-user", "test-user")
        page = self.client.get("/")
        summary = self.client.get("/api/admin/summary")
        chroma = self.client.get("/api/admin/chroma")
        upload = self.client.post(
            "/api/admin/upload",
            files={"file": ("guide.pdf", b"%PDF-test", "application/pdf")},
            headers={"x-csrf-token": csrf_token},
        )

        self.assertEqual(page.status_code, 200)
        self.assertIn('id="admin-tab" hidden', page.text)
        self.assertEqual(summary.status_code, 403)
        self.assertEqual(chroma.status_code, 403)
        self.assertEqual(upload.status_code, 403)

    def test_chroma_inspection_is_admin_only_and_paginates(self) -> None:
        self.assertEqual(self.client.get("/api/admin/chroma").status_code, 401)
        csrf_token = self.login("test-admin", "test-admin")
        with patch(
            "hr_assist_lg_proj.web.app.inspect_vector_store",
            return_value={
                "collection": "employee_handbook_test",
                "count": 1,
                "offset": 0,
                "limit": 1,
                "records": [
                    {
                        "id": "chunk-1",
                        "document": "Handbook chunk",
                        "metadata": {"page": 2},
                    }
                ],
            },
        ) as inspect:
            response = self.client.get("/api/admin/chroma?limit=1")

        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["records"][0]["document"], "Handbook chunk")
        inspect.assert_called_once_with(
            self.handbook_path,
            offset=0,
            limit=1,
        )

    def test_pages_load_separate_templates_and_static_assets(self) -> None:
        health = self.client.get("/api/health")
        login_page = self.client.get("/login")
        self.login("test-user", "test-user")
        app_page = self.client.get("/")
        stylesheet = self.client.get("/static/styles.css")
        app_script = self.client.get("/static/app.js")
        login_script = self.client.get("/static/login.js")

        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok"})
        self.assertEqual(login_page.status_code, 200)
        self.assertIn('<body class="login-page">', login_page.text)
        self.assertIn('href="/static/styles.css"', login_page.text)
        self.assertIn('src="/static/login.js"', login_page.text)
        self.assertEqual(app_page.status_code, 200)
        self.assertIn('<body class="app-page">', app_page.text)
        self.assertIn('href="/static/styles.css"', app_page.text)
        self.assertIn('src="/static/app.js"', app_page.text)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertEqual(app_script.status_code, 200)
        self.assertEqual(login_script.status_code, 200)

    def test_chat_history_is_persisted_and_scoped_to_account(self) -> None:
        csrf_token = self.login("test-user", "test-user")
        conversation = self.client.post(
            "/api/conversations",
            json={"provider": "openai"},
            headers={"x-csrf-token": csrf_token},
        ).json()

        with patch(
            "hr_assist_lg_proj.web.app.create_chat_model",
            return_value=OutOfScopeModel(responses=["unused"]),
        ):
            response = self.client.post(
                f"/api/conversations/{conversation['id']}/messages",
                json={"message": "What is the weather?", "provider": "openai"},
                headers={"x-csrf-token": csrf_token},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsNone(response.json()["usage"])

        history = self.client.get(
            f"/api/conversations/{conversation['id']}/messages"
        )
        self.assertEqual(history.status_code, 200)
        self.assertEqual(
            [message["role"] for message in history.json()["messages"]],
            ["user", "assistant"],
        )

        self.client.post(
            "/api/logout",
            headers={"x-csrf-token": csrf_token},
        )
        self.login("test-admin", "test-admin")
        other_account_history = self.client.get(
            f"/api/conversations/{conversation['id']}/messages"
        )
        self.assertEqual(other_account_history.status_code, 404)

    def test_usage_summary_aggregates_all_accounts(self) -> None:
        repository = ConversationRepository(self.database_path)
        repository.initialize()
        user_conversation = repository.create_conversation("test-user", "openai")
        admin_conversation = repository.create_conversation("test-admin", "gemini")
        repository.add_assistant_message(
            "test-user",
            user_conversation["id"],
            "user answer",
            "openai",
            12,
            5,
        )
        repository.add_assistant_message(
            "test-admin",
            admin_conversation["id"],
            "admin answer",
            "gemini",
            20,
            8,
        )

        summary = repository.get_usage_summary()
        self.assertEqual(summary["totals"]["assistant_messages"], 2)
        self.assertEqual(summary["totals"]["input_tokens"], 32)
        self.assertEqual(summary["totals"]["output_tokens"], 13)
