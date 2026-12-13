"""FastAPI application for authenticated employee-guide RAG access."""

import asyncio
import hmac
import logging
import re
import secrets
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware

from hr_assist_lg_proj.config.settings import (
    DATABASE_PATH,
    HANDBOOK_PATH,
    PROCESSED_ARTIFACTS_DIR,
    SESSION_COOKIE_SECURE,
    SESSION_SECRET,
    WEB_HOST,
    WEB_PORT,
)
from hr_assist_lg_proj.constants.app_constants import (
    MAX_CONTEXT_MESSAGES,
    MAX_UPLOAD_BYTES,
)
from hr_assist_lg_proj.enums.model_provider import ModelProvider
from hr_assist_lg_proj.graph.nodes import message_text
from hr_assist_lg_proj.graph.state import HRState
from hr_assist_lg_proj.graph.workflow import build_graph
from hr_assist_lg_proj.providers.chat import create_chat_model
from hr_assist_lg_proj.retrieval.retriever import build_retriever
from hr_assist_lg_proj.retrieval.vector_store import inspect_vector_store
from hr_assist_lg_proj.web.auth import authenticate, validate_account_configuration
from hr_assist_lg_proj.web.repository import ConversationRepository

logger = logging.getLogger(__name__)
IndexBuilder = Callable[[Path], BaseRetriever]
WEB_DIRECTORY = Path(__file__).parent


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=256)


class NewConversationRequest(BaseModel):
    provider: ModelProvider


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    provider: ModelProvider


def _session_user(request: Request) -> dict[str, str] | None:
    user = request.session.get("user")
    if not isinstance(user, dict):
        return None
    username = user.get("username")
    role = user.get("role")
    if not isinstance(username, str) or role not in {"admin", "user"}:
        return None
    return {"username": username, "role": role}


def require_user(request: Request) -> dict[str, str]:
    user = _session_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="Sign-in required.")
    return user


def require_admin(user: dict[str, str] = Depends(require_user)) -> dict[str, str]:
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Administrator access required.")
    return user


def require_csrf(request: Request) -> None:
    expected = request.session.get("csrf_token")
    provided = request.headers.get("x-csrf-token")
    if (
        not isinstance(expected, str)
        or not isinstance(provided, str)
        or not hmac.compare_digest(expected, provided)
    ):
        raise HTTPException(status_code=403, detail="Invalid or missing CSRF token.")


def _summarize_usage(
    usage_by_model: Mapping[str, object],
) -> dict[str, int] | None:
    if not usage_by_model:
        return None

    input_tokens = 0
    output_tokens = 0
    for usage in usage_by_model.values():
        if not isinstance(usage, Mapping):
            return None
        input_count = usage.get("input_tokens")
        output_count = usage.get("output_tokens")
        if not isinstance(input_count, int) or not isinstance(output_count, int):
            return None
        input_tokens += input_count
        output_tokens += output_count
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _messages_for_graph(
    rows: list[dict[str, object]],
) -> list[AnyMessage]:
    messages: list[AnyMessage] = []
    for row in rows:
        content = str(row["content"])
        if row["role"] == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))
    return messages


def _active_path(
    repository: ConversationRepository,
    default_path: Path,
    processed_dir: Path,
) -> Path:
    stored_path = repository.get_active_handbook_path()
    if stored_path is None:
        selected_path = default_path.resolve()
    else:
        selected_path = Path(stored_path).resolve()
        processed_root = processed_dir.resolve()
        if selected_path != default_path.resolve() and processed_root not in selected_path.parents:
            raise ValueError("The saved active handbook path is outside approved data folders.")
    if not selected_path.is_file():
        raise FileNotFoundError(f"Active employee handbook not found at {selected_path}.")
    return selected_path


def create_app(
    *,
    database_path: Path = DATABASE_PATH,
    processed_dir: Path = PROCESSED_ARTIFACTS_DIR,
    handbook_path: Path = HANDBOOK_PATH,
    index_builder: IndexBuilder = build_retriever,
    session_secret: str | None = SESSION_SECRET,
) -> FastAPI:
    """Create the web app, allowing tests to inject isolated storage and indexing."""
    secret = session_secret or secrets.token_urlsafe(32)
    validate_account_configuration()
    if not session_secret:
        logger.warning(
            "SESSION_SECRET is unset; active login cookies will expire when the app restarts."
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        repository = ConversationRepository(database_path)
        repository.initialize()
        selected_handbook = _active_path(repository, handbook_path, processed_dir)
        app.state.repository = repository
        app.state.active_handbook = selected_handbook
        app.state.retriever = await run_in_threadpool(
            index_builder,
            selected_handbook,
        )
        app.state.upload_lock = asyncio.Lock()
        yield

    application = FastAPI(
        title="WEKNOWTH Employee Guide Assistant",
        lifespan=lifespan,
    )
    application.mount(
        "/static",
        StaticFiles(directory=WEB_DIRECTORY / "static"),
        name="static",
    )
    application.add_middleware(
        SessionMiddleware,
        secret_key=secret,
        same_site="lax",
        https_only=SESSION_COOKIE_SECURE,
    )

    @application.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.get("/", response_class=HTMLResponse)
    def home(request: Request) -> Response:
        if _session_user(request) is None:
            return RedirectResponse("/login", status_code=303)
        page = (WEB_DIRECTORY / "templates" / "app.html").read_text(
            encoding="utf-8"
        )
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    @application.get("/login", response_class=HTMLResponse)
    def login_page(request: Request) -> Response:
        if _session_user(request) is not None:
            return RedirectResponse("/", status_code=303)
        page = (WEB_DIRECTORY / "templates" / "login.html").read_text(
            encoding="utf-8"
        )
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    @application.get("/api/session")
    def session_info(request: Request) -> dict[str, object]:
        csrf_token = request.session.get("csrf_token")
        if not isinstance(csrf_token, str):
            csrf_token = secrets.token_urlsafe(32)
            request.session["csrf_token"] = csrf_token
        return {"csrf_token": csrf_token, "user": _session_user(request)}

    @application.post("/api/login", dependencies=[Depends(require_csrf)])
    def login(payload: LoginRequest, request: Request) -> dict[str, object]:
        user = authenticate(payload.username, payload.password)
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        request.session.clear()
        csrf_token = secrets.token_urlsafe(32)
        request.session["csrf_token"] = csrf_token
        request.session["user"] = {"username": user.username, "role": user.role}
        return {
            "user": {"username": user.username, "role": user.role},
            "csrf_token": csrf_token,
        }

    @application.post(
        "/api/logout",
        dependencies=[Depends(require_user), Depends(require_csrf)],
    )
    def logout(request: Request) -> dict[str, bool]:
        request.session.clear()
        return {"logged_out": True}

    @application.get("/api/conversations")
    def list_conversations(
        request: Request,
        user: dict[str, str] = Depends(require_user),
    ) -> list[dict[str, object]]:
        return request.app.state.repository.list_conversations(user["username"])

    @application.post(
        "/api/conversations",
        dependencies=[Depends(require_csrf)],
    )
    def create_conversation(
        payload: NewConversationRequest,
        request: Request,
        user: dict[str, str] = Depends(require_user),
    ) -> dict[str, object]:
        return request.app.state.repository.create_conversation(
            user["username"],
            payload.provider.value,
        )

    @application.get("/api/conversations/{conversation_id}/messages")
    def list_messages(
        conversation_id: str,
        request: Request,
        user: dict[str, str] = Depends(require_user),
    ) -> dict[str, object]:
        conversation = request.app.state.repository.get_conversation(
            user["username"],
            conversation_id,
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        messages = request.app.state.repository.list_messages(
            user["username"],
            conversation_id,
        )
        return {"conversation": conversation, "messages": messages or []}

    @application.post(
        "/api/conversations/{conversation_id}/messages",
        dependencies=[Depends(require_csrf)],
    )
    def send_message(
        conversation_id: str,
        payload: ChatRequest,
        request: Request,
        user: dict[str, str] = Depends(require_user),
    ) -> dict[str, object]:
        owner = user["username"]
        conversation = request.app.state.repository.get_conversation(
            owner,
            conversation_id,
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

        question = payload.message.strip()
        if not question:
            raise HTTPException(status_code=422, detail="Message cannot be blank.")
        repository: ConversationRepository = request.app.state.repository
        repository.add_user_message(
            owner,
            conversation_id,
            question,
            payload.provider.value,
        )
        stored_messages = repository.list_messages(owner, conversation_id) or []
        graph_messages = _messages_for_graph(
            stored_messages[-MAX_CONTEXT_MESSAGES:]
        )
        callback = UsageMetadataCallbackHandler()
        try:
            model: BaseChatModel = create_chat_model(payload.provider)
            graph = build_graph(
                llm=model,
                retriever=request.app.state.retriever,
            )
            graph_input: HRState = {"messages": graph_messages}
            result = graph.invoke(
                graph_input,
                config={"callbacks": [callback]},
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        new_messages = result["messages"][len(graph_messages):]
        assistant_message = next(
            (
                message
                for message in reversed(new_messages)
                if isinstance(message, AIMessage) and not message.tool_calls
            ),
            None,
        )
        if assistant_message is None:
            raise RuntimeError("The graph completed without an assistant response.")

        answer = message_text(assistant_message)
        if not answer.strip():
            raise RuntimeError("The graph returned an empty assistant response.")
        usage = _summarize_usage(callback.usage_metadata)
        repository.add_assistant_message(
            owner,
            conversation_id,
            answer,
            payload.provider.value,
            usage["input_tokens"] if usage else None,
            usage["output_tokens"] if usage else None,
        )
        updated_conversation = repository.get_conversation(owner, conversation_id)
        return {
            "answer": answer,
            "usage": usage,
            "title": (
                updated_conversation["title"]
                if updated_conversation is not None
                else conversation["title"]
            ),
        }

    @application.get(
        "/api/admin/summary",
        dependencies=[Depends(require_admin)],
    )
    def admin_summary(request: Request) -> dict[str, object]:
        handbook = request.app.state.active_handbook
        return {
            "active_handbook": handbook.name if handbook is not None else None,
            "usage": request.app.state.repository.get_usage_summary(),
        }

    @application.get(
        "/api/admin/chroma",
        dependencies=[Depends(require_admin)],
    )
    def admin_chroma(
        request: Request,
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=20, ge=1, le=50),
    ) -> dict[str, object]:
        handbook: Path = request.app.state.active_handbook
        return inspect_vector_store(handbook, offset=offset, limit=limit)

    @application.post(
        "/api/admin/upload",
        dependencies=[Depends(require_csrf)],
    )
    async def upload_handbook(
        request: Request,
        file: UploadFile = File(...),
        user: dict[str, str] = Depends(require_admin),
    ) -> dict[str, object]:
        repository: ConversationRepository = request.app.state.repository
        processed_dir.mkdir(parents=True, exist_ok=True)
        upload_id = uuid4().hex
        staging_path = processed_dir / f".upload-{upload_id}.pdf"
        original_name = (
            (file.filename or "handbook.pdf")
            .replace("\\", "/")
            .rsplit("/", 1)[-1]
        )
        if not original_name.lower().endswith(".pdf"):
            raise HTTPException(status_code=415, detail="Upload must use a .pdf file.")
        safe_name = re.sub(
            r"[^A-Za-z0-9._-]+",
            "_",
            original_name,
        ).strip("._")
        safe_name = safe_name or "handbook.pdf"
        safe_name = safe_name[:120]
        if not safe_name.lower().endswith(".pdf"):
            safe_name = f"{safe_name[:116]}.pdf"
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        final_path = processed_dir / f"{timestamp}-{upload_id}-{safe_name}"

        size = 0
        prefix = b""
        try:
            with staging_path.open("xb") as destination:
                while chunk := await file.read(64 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail=f"PDF exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
                        )
                    if len(prefix) < 5:
                        prefix += chunk[: 5 - len(prefix)]
                    destination.write(chunk)
            if prefix != b"%PDF-":
                raise HTTPException(status_code=415, detail="Upload must be a valid PDF file.")

            async with request.app.state.upload_lock:
                new_retriever = await run_in_threadpool(index_builder, staging_path)
                staging_path.replace(final_path)
                repository.set_active_handbook_path(final_path)
                request.app.state.retriever = new_retriever
                request.app.state.active_handbook = final_path
        finally:
            await file.close()
            if staging_path.exists():
                staging_path.unlink()

        logger.info(
            "Admin %s refreshed the persistent Chroma handbook index.",
            user["username"],
        )
        return {"active_handbook": final_path.name, "refreshed": True}

    return application


app = create_app()


def run() -> None:
    """Run the FastAPI app with Uvicorn."""
    import uvicorn

    uvicorn.run(app, host=WEB_HOST, port=WEB_PORT)
