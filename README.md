# WEKNOWTH Employee Guide Assistant

## Problem statement

Employees often need quick answers about leave, probation, payroll, travel,
reimbursements, and other handbook policies. Repeated manual questions can slow
HR down and lead to inconsistent answers. This project provides a conversational
assistant that grounds policy answers in the official employee handbook and uses
deterministic tools for calculations and specific request checks.

## Purpose

The project demonstrates a LangGraph-based assistant that routes each question
to the right workflow:

- **Policy question:** retrieve relevant passages from the employee handbook and
  have the model answer from that context with citations.
- **HR calculation or request check:** call a deterministic HR tool, then
  explain its result.
- **Out of scope:** return a fixed message describing the assistant's supported
  topics.

The browser application adds sign-in, account-scoped conversation history,
OpenAI/Gemini chat-model selection, and an administrator view for handbook
uploads and token usage. A terminal interface is also available.

## Architecture

```mermaid
flowchart LR
    Browser[FastAPI browser UI] --> API[FastAPI application]
    CLI[Terminal CLI] --> Graph[LangGraph workflow]
    API --> Graph
    Graph --> Router[Structured question router]
    Router -->|policy_question| Retriever[Handbook retriever]
    Router -->|hr_action| Agent[HR tool agent]
    Router -->|out_of_scope| Fixed[Fixed supported-topics response]
    Retriever <--> Chroma[(Persistent Chroma DB)]
    Agent --> Tools[Deterministic HR tools]
    Tools -->|Rejected request| Retriever
    Retriever -->|Policy-question context| PolicyAnswer[Policy answer with citations]
    Retriever -->|Rejected-action context| Agent
    PolicyAnswer --> Response[Assistant response]
    Agent --> Response
    Fixed --> Response
    Response --> Clients[Browser or terminal response]
    API --> SQLite[(SQLite conversations and usage)]
```

![WEKNOWTH application architecture](docs/App_Architecture.png)

The browser app is served by FastAPI; the terminal interface uses the same
LangGraph workflow. The graph routes general policy questions to handbook
retrieval, calculations and specific request checks to deterministic HR tools,
and unrelated questions to a fixed response. If a tool rejects a request, the
graph retrieves the relevant handbook section so the assistant can explain the
rule.

At web-app startup, FastAPI initializes SQLite and resolves the active handbook
(the saved upload path, or the configured default PDF). The PDF is split into
overlapping chunks with page metadata. Chroma persists vectors locally under
`artifacts/vector_db/`. Collections are identified by handbook contents, embedding
provider/model, and chunk settings, so matching indexes are reused after
restarts. A changed handbook, embedding configuration, or chunk setting gets a
new collection.

Uploaded PDFs are archived under `artifacts/processed/`; SQLite stores the
active handbook path, account-scoped conversations, messages, and available
token-usage data.

## Project structure

```text
.
├── README.md
├── main.py                         # Top-level CLI entry point
├── pyproject.toml                  # Package metadata, dependencies, commands
├── requirements.txt                # Legacy/minimal dependency list
├── data/
│   ├── source/                      # Source employee handbook PDF
│   └── hr_assistant.sqlite3         # Local conversation database (generated)
├── artifacts/
│   ├── processed/                   # Uploaded handbook PDFs (generated)
│   └── vector_db/                   # Persistent local Chroma index (generated)
├── docs/
│   ├── App_Architecture.png            # Current application architecture
│   ├── weknowth_hr_assistant_deck.html # Current application presentation
│   └── *_walkthrough.html           # LangGraph learning walkthroughs
├── src/hr_assist_lg_proj/
│   ├── cli.py                       # Terminal Q&A loop
│   ├── config/
│   │   ├── settings.py              # Environment, provider, and path settings
│   │   └── logging_config.py        # Console logging setup
│   ├── constants/
│   │   └── app_constants.py         # Defaults, limits, and stable identifiers
│   ├── enums/
│   │   └── model_provider.py        # OpenAI/Gemini provider values
│   ├── graph/
│   │   ├── state.py                 # Shared LangGraph state schema
│   │   ├── nodes.py                 # Router, retrieval, and answer nodes
│   │   ├── edges.py                 # Conditional routing decisions
│   │   └── workflow.py              # Graph assembly and compilation
│   ├── ingestion/
│   │   ├── handbook_loader.py       # Read handbook PDF pages
│   │   └── chunker.py               # Split pages into retrieval chunks
│   ├── prompts/
│   │   └── hr_assistant.py          # Router and answer instructions
│   ├── providers/
│   │   ├── chat.py                  # Chat model factory
│   │   └── embeddings.py            # Embedding model factory
│   ├── retrieval/
│   │   ├── vector_store.py          # Build or reuse persistent Chroma indexes
│   │   ├── retriever.py             # Configure handbook retrieval
│   │   └── citations.py             # Format source/page citations
│   ├── tools/
│   │   ├── leave.py                 # Leave checks and earned-leave accrual
│   │   ├── payroll.py               # Probation and payroll calculations
│   │   ├── expenses.py              # Reimbursements and travel allowances
│   │   ├── benefits.py              # Remote-work allowance calculation
│   │   └── __init__.py              # Register the graph's HR tools
│   └── web/
│       ├── app.py                   # FastAPI routes and graph integration
│       ├── auth.py                  # Demo-account validation
│       ├── repository.py            # SQLite conversation and usage storage
│       ├── templates/
│       │   ├── login.html           # Sign-in page markup
│       │   └── app.html             # Chat, history, and admin page markup
│       └── static/
│           ├── styles.css           # Shared page styling
│           ├── login.js             # Sign-in behavior
│           └── app.js               # Chat, history, and admin behavior
└── tests/unit/
    ├── test_rag_workflow.py         # Graph and HR workflow tests
    ├── test_web_app.py              # API, authentication, and UI tests
    └── test_vector_store.py         # Persistent Chroma index behavior
```

## Class responsibilities

| Class or type | File | Purpose |
| --- | --- | --- |
| `ModelProvider` | `src/hr_assist_lg_proj/enums/model_provider.py` | Defines supported OpenAI and Gemini provider identifiers and validates configured values. |
| `HRState` | `src/hr_assist_lg_proj/graph/state.py` | Typed state shared across graph nodes, including messages, route, policy context, and rejection status. |
| `RouteDecision` | `src/hr_assist_lg_proj/graph/nodes.py` | Validates the router model's structured route and reason. |
| `HRNodes` | `src/hr_assist_lg_proj/graph/nodes.py` | Implements the graph's routing, policy retrieval, policy-answer, tool-agent, and out-of-scope node behavior. |
| `AuthenticatedUser` | `src/hr_assist_lg_proj/web/auth.py` | Represents an authenticated demo account and its `admin` or `user` role. |
| `UsageCounts` | `src/hr_assist_lg_proj/web/repository.py` | Types the aggregate assistant-message and token counters. |
| `ProviderUsage` | `src/hr_assist_lg_proj/web/repository.py` | Adds a provider name to a provider-specific usage aggregate. |
| `UsageSummary` | `src/hr_assist_lg_proj/web/repository.py` | Types the combined totals and per-provider usage response. |
| `ConversationRepository` | `src/hr_assist_lg_proj/web/repository.py` | Creates and queries SQLite conversations, messages, active-handbook settings, and token usage. |
| `LoginRequest` | `src/hr_assist_lg_proj/web/app.py` | Validates sign-in request fields. |
| `NewConversationRequest` | `src/hr_assist_lg_proj/web/app.py` | Validates the provider selected when creating a conversation. |
| `ChatRequest` | `src/hr_assist_lg_proj/web/app.py` | Validates a chat message and its selected provider. |

The HR tools are functions rather than classes. `tools/__init__.py` registers
them with LangGraph: leave validation/accrual, probation and payroll
calculations, reimbursement validation, remote-work allowance, and travel
daily allowance.

## Setup and run

Use Python 3.12 or newer and install the project dependencies:

```powershell
uv sync
```

Create a local `.env` from the example and set the provider API key(s):

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

The chat provider is
selected with `LLM_PROVIDER=openai` or `LLM_PROVIDER=gemini`; the browser UI
also lets each conversation choose OpenAI or Gemini. Embeddings use the
independently configured `EMBEDDING_PROVIDER`. Set `OPENAI_API_KEY` or
`GOOGLE_API_KEY` (`GEMINI_API_KEY` is also accepted for Google).

The default handbook is the bundled
`data/source/WEKNOWTH_Employee_Handbook.pdf`; set `HANDBOOK_PATH` in `.env` to
another PDF if needed. On first startup, or after a handbook,
embedding configuration, or chunk setting change, the app creates a Chroma
collection under `artifacts/vector_db/`. Existing matching collections are
reused. Old collections are retained for reuse; deleting
`artifacts/vector_db/` discards all local vector indexes.

Start the browser application:

```powershell
uv run hr-assist-web
```

Then open `http://127.0.0.1:8000`. Start the terminal assistant instead with:

```powershell
uv run hr-assist-lg-proj
```

### Verify the running app and inspect ChromaDB

The health endpoint confirms the web server is responding:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Sign in to the browser as the administrator and open **Admin → ChromaDB index**.
The read-only index view shows the active collection name, stored chunk count,
chunk IDs, page metadata, and document text, with paging controls. The data is
read directly from `artifacts/vector_db/`; administrator authentication is
required. The admin view also shows the active handbook and token usage.

For local demonstrations, the default accounts are `admin` / `admin` and
`user` / `user`. Change these credentials and set a strong `SESSION_SECRET`
before exposing the application beyond a local development environment. Use
HTTPS and set `SESSION_COOKIE_SECURE=true` in deployed environments.

Handbook text is sent to the configured embedding provider when vectors need
to be created; chat prompts and retrieved context are sent to the selected chat
provider. Use only providers approved for the handbook and employee data.

## Tests

Run the unit tests from the project root:

```powershell
uv run python -m unittest discover -s tests/unit
```

