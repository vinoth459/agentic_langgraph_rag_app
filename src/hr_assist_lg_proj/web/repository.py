"""SQLite persistence for per-account conversations and token usage."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, TypedDict
from uuid import uuid4


class UsageCounts(TypedDict):
    assistant_messages: int
    metered_messages: int
    input_tokens: int
    output_tokens: int


class ProviderUsage(UsageCounts):
    provider: str


class UsageSummary(TypedDict):
    totals: UsageCounts
    providers: list[ProviderUsage]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class ConversationRepository:
    """Store conversations, messages, usage, and the active handbook path."""

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    title TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS conversations_owner_updated
                    ON conversations(owner, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL
                        REFERENCES conversations(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    input_tokens INTEGER CHECK(input_tokens IS NULL OR input_tokens >= 0),
                    output_tokens INTEGER CHECK(output_tokens IS NULL OR output_tokens >= 0),
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS messages_conversation_id
                    ON messages(conversation_id, id);

                CREATE TABLE IF NOT EXISTS app_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def create_conversation(self, owner: str, provider: str) -> dict[str, str]:
        conversation_id = uuid4().hex
        now = _utc_now()
        conversation = {
            "id": conversation_id,
            "owner": owner,
            "title": "New conversation",
            "provider": provider,
            "created_at": now,
            "updated_at": now,
        }
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversations
                    (id, owner, title, provider, created_at, updated_at)
                VALUES (:id, :owner, :title, :provider, :created_at, :updated_at)
                """,
                conversation,
            )
        return conversation

    def list_conversations(self, owner: str) -> list[dict[str, object]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.id, c.title, c.provider, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations AS c
                LEFT JOIN messages AS m ON m.conversation_id = c.id
                WHERE c.owner = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                """,
                (owner,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(
        self,
        owner: str,
        conversation_id: str,
    ) -> dict[str, object] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, owner, title, provider, created_at, updated_at
                FROM conversations
                WHERE id = ? AND owner = ?
                """,
                (conversation_id, owner),
            ).fetchone()
        return dict(row) if row is not None else None

    def list_messages(
        self,
        owner: str,
        conversation_id: str,
    ) -> list[dict[str, object]] | None:
        with self._connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND owner = ?",
                (conversation_id, owner),
            ).fetchone()
            if exists is None:
                return None
            rows = connection.execute(
                """
                SELECT id, role, content, provider, input_tokens, output_tokens,
                       created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id
                """,
                (conversation_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_user_message(
        self,
        owner: str,
        conversation_id: str,
        content: str,
        provider: str,
    ) -> bool:
        now = _utc_now()
        with self._connection() as connection:
            conversation = connection.execute(
                """
                SELECT title FROM conversations WHERE id = ? AND owner = ?
                """,
                (conversation_id, owner),
            ).fetchone()
            if conversation is None:
                return False

            connection.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, provider, created_at)
                VALUES (?, 'user', ?, ?, ?)
                """,
                (conversation_id, content, provider, now),
            )
            title = conversation["title"]
            if title == "New conversation":
                title = content.strip().replace("\n", " ")[:80] or title
            connection.execute(
                """
                UPDATE conversations
                SET title = ?, provider = ?, updated_at = ?
                WHERE id = ? AND owner = ?
                """,
                (title, provider, now, conversation_id, owner),
            )
        return True

    def add_assistant_message(
        self,
        owner: str,
        conversation_id: str,
        content: str,
        provider: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> bool:
        now = _utc_now()
        with self._connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE id = ? AND owner = ?",
                (conversation_id, owner),
            ).fetchone()
            if exists is None:
                return False
            connection.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, provider, input_tokens,
                     output_tokens, created_at)
                VALUES (?, 'assistant', ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    content,
                    provider,
                    input_tokens,
                    output_tokens,
                    now,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return True

    def get_active_handbook_path(self) -> str | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT value FROM app_settings WHERE key = 'active_handbook_path'"
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def set_active_handbook_path(self, handbook_path: Path) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO app_settings(key, value)
                VALUES ('active_handbook_path', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (str(handbook_path.resolve()),),
            )

    def get_usage_summary(self) -> UsageSummary:
        with self._connection() as connection:
            totals = connection.execute(
                """
                SELECT COUNT(*) AS assistant_messages,
                       COUNT(input_tokens) AS metered_messages,
                       COALESCE(SUM(input_tokens), 0) AS input_tokens,
                       COALESCE(SUM(output_tokens), 0) AS output_tokens
                FROM messages
                WHERE role = 'assistant'
                """
            ).fetchone()
            providers = connection.execute(
                """
                SELECT provider,
                       COUNT(*) AS assistant_messages,
                       COUNT(input_tokens) AS metered_messages,
                       COALESCE(SUM(input_tokens), 0) AS input_tokens,
                       COALESCE(SUM(output_tokens), 0) AS output_tokens
                FROM messages
                WHERE role = 'assistant'
                GROUP BY provider
                ORDER BY provider
                """
            ).fetchall()
        return {
            "totals": {
                "assistant_messages": int(totals["assistant_messages"]),
                "metered_messages": int(totals["metered_messages"]),
                "input_tokens": int(totals["input_tokens"]),
                "output_tokens": int(totals["output_tokens"]),
            },
            "providers": [
                {
                    "provider": str(row["provider"]),
                    "assistant_messages": int(row["assistant_messages"]),
                    "metered_messages": int(row["metered_messages"]),
                    "input_tokens": int(row["input_tokens"]),
                    "output_tokens": int(row["output_tokens"]),
                }
                for row in providers
            ],
        }
