# LangGraph RAG Minimal: Self-Correcting RAG Agent

[![CI](https://github.com/BoilerShelf/langgraph-rag-minimal/actions/workflows/ci.yml/badge.svg)](https://github.com/BoilerShelf/langgraph-rag-minimal/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A self-correcting RAG agent in LangGraph: retrieve, grade what was found, rewrite the question when the results are weak, and answer with citations or stop with a clear not-found. Each step is streamed as it finishes. It is a small backend for developers who want to see how a LangGraph RAG loop works before building their own.

You bring the model: add your own API key, or plug in your own LangChain or LlamaIndex model. Without a key the app still starts, and a question returns a clear error that names the variable to set.

Need the full application? See [LangGraph RAG Agent, PostgreSQL Edition](https://www.boilershelf.com/store/rag-starter-kits/langgraph-rag-agent-postgresql-edition?utm_source=github&utm_medium=readme&utm_campaign=langgraph-rag-minimal).

## Example: LangGraph RAG streamed step by step

A real run with `MODEL_PROVIDER=google_genai` and `gemini-3.5-flash-lite`, asking `What is the notice period for cancelling?`. The citation text is shortened here:

```text
event: start
data: {"provider": "google_genai", "model": "gemini-3.5-flash-lite"}

event: step
data: {"node": "retrieve", "attempt": 1, "summary": "4 chunks", "query": "What is the notice period for cancelling?"}

event: step
data: {"node": "grade_documents", "attempt": 1, "relevant": true, "reason": "Document 1 states that either party may terminate the contract by giving 30 days written notice."}

event: step
data: {"node": "generate", "attempt": 1, "summary": "1 citation"}

event: answer
data: {"text": "The notice period for cancelling the contract is 30 days of written notice [1].", "found": true, "attempts": 1, "citations": [{"n": 1, "source": "contract.txt", "text": "Termination. Either party may terminate this contract by giving 30 days written notice. ..."}]}

event: end
data: {"status": "completed"}
```

## Features
- A LangGraph `StateGraph` with four nodes: retrieve, grade documents, rewrite query, generate.
- Self-correction: weak results trigger a rewritten search, up to `MAX_RETRIES` times.
- Cited answers: only citation numbers that point at a retrieved chunk are kept.
- A clear not-found: no answer is ever written from weak context.
- Every finished node is streamed as a Server-Sent Event.
- A provider folder: LangChain providers by name, LlamaIndex, or your own model.

**Stack:** Python 3.12, FastAPI, LangGraph, Qdrant, LangChain, LlamaIndex (optional), Docker Compose, pytest.

## Quick start: run LangGraph RAG locally

Needs Docker and an API key from your model provider.

```bash
git clone https://github.com/BoilerShelf/langgraph-rag-minimal.git
cd langgraph-rag-minimal
cp backend/.env.example backend/.env
```

Open `backend/.env` and set `MODEL_API_KEY` (or `OPENAI_API_KEY`) and a `MODEL_NAME` that your provider offers today. The default provider is `openai`; see [Choose a model](#choose-a-model) for the others. Then:

```bash
docker compose up
```

The first start downloads the embedding model (about 130 MB) and loads three sample documents into Qdrant. Later starts reuse the download. The API is on http://localhost:8000 and the interactive docs are at http://localhost:8000/docs.

Ask a question and watch the loop work:

```bash
curl -N -X POST http://localhost:8000/api/v1/query/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "How many days does standard delivery take?"}'
```

Three questions to try against the sample documents:

| Question | What to expect |
|---|---|
| `How many days does standard delivery take?` | Retrieve, grade, generate: a cited answer on the first attempt |
| `What is the notice period for cancelling?` | Usually the same, from the contract |
| `What is the CEO's favourite colour?` | Not in the documents: the agent rewrites the question up to `MAX_RETRIES` times, then returns `found: false` with no citations |

What a real model grades and rewrites depends on the model, so the exact steps can differ from run to run.

Without a key the same request returns `400` with `PROVIDER_KEY_MISSING` and no stream starts.

## How the LangGraph RAG loop works

```text
START -> retrieve -> grade_documents --relevant--------------> generate -> END
             ^               |
             |               +--weak, rewrites left--> rewrite_query
             +----------------------------------------------+
                             +--weak, no rewrites left--> END (not found)
```

- `retrieve` searches the sample documents in Qdrant (dense vectors from the local `bge-small` embedder).
- `grade_documents` asks the model whether the chunks contain what is needed to answer.
- `rewrite_query` asks the model for a better search query, and the loop searches again.
- `generate` writes the answer from the numbered chunks and cites them as `[1]`, `[2]`.
- When `MAX_RETRIES` rewrites have been used without relevant context, the graph ends without a `generate` step, so no answer is ever written from weak context.
- Only citation numbers that point at a retrieved chunk are kept. Others are removed from the answer.

The graph is in `backend/app/services/graph.py`, and the routing function is a plain function with its own tests.

## API: the streaming query endpoint

`POST /api/v1/query/stream`

```json
{"question": "What is the notice period for cancelling?"}
```

`question` is 1 to 1,000 characters and not blank. The response is `text/event-stream`. Each frame is an `event:` line, one `data:` line holding a JSON object, and a blank line:

```text
event: start
data: {"provider": "openai", "model": "<model id>"}

event: step
data: {"node": "retrieve", "attempt": 1, "summary": "4 chunks", "query": "What is the notice period for cancelling?"}

event: step
data: {"node": "grade_documents", "attempt": 1, "relevant": true, "reason": "..."}

event: step
data: {"node": "generate", "attempt": 1, "summary": "1 citation"}

event: answer
data: {"text": "... [1]", "found": true, "attempts": 1, "citations": [{"n": 1, "source": "contract.txt", "text": "..."}]}

event: end
data: {"status": "completed"}
```

| Event | When |
|---|---|
| `start` | First event: the provider and the model |
| `step` | One per finished node. `retrieve` and `rewrite_query` carry the `query`; `grade_documents` carries `relevant` and `reason` |
| `answer` | Once, at the end. `found: false` has a fixed message and no citations |
| `error` | A node failed: `{"code": "QUERY_FAILED", "message": "The query failed."}`. The details go to the server log |
| `end` | `completed` or `failed`. Always the last event while the client is connected |

Errors found before a stream starts are plain JSON:

| Status | `error.code` | Cause |
|---|---|---|
| `422` | `VALIDATION_ERROR` | Empty, blank or too long `question` |
| `400` | `PROVIDER_KEY_MISSING` | No key for the provider. The message names the variable |
| `400` | `PROVIDER_PACKAGE_MISSING` | The provider's package is not installed. The message names the command |
| `400` | `PROVIDER_UNKNOWN` | `MODEL_PROVIDER` is not a known value |
| `400` | `MODEL_FACTORY_INVALID` | `MODEL_FACTORY` cannot be loaded or does not return a model |

If the client closes the connection mid-run, the server logs `run cancelled`.

## Choose a model

Set `MODEL_PROVIDER` in `backend/.env`. Each value is one provider in `backend/app/providers/`:

| `MODEL_PROVIDER` | Library | Needs |
|---|---|---|
| `openai` | LangChain (installed by default) | `MODEL_NAME`, `MODEL_API_KEY` or `OPENAI_API_KEY` |
| `anthropic`, `google_genai`, `groq` | LangChain | The package: `uv sync --extra anthropic`, `--extra google` or `--extra groq`. Then `MODEL_NAME` and `MODEL_API_KEY` |
| `llamaindex:openai` | LlamaIndex | `uv sync --extra llamaindex`, then `MODEL_NAME` and `MODEL_API_KEY` |
| `custom` | Your own LangChain or LlamaIndex model | `MODEL_FACTORY=my_models:build_model` |

`MODEL_NAME` is a model id from your provider's current list. With Docker, build the extra in: `EXTRAS="--extra google" docker compose up --build`. The default image has OpenAI only. A provider whose package is missing returns a `400` that names the command to run.

**What has been checked.** The tests run the whole loop with a fake model and a fake embedder against a real Qdrant. The local embedder and the Qdrant search were run for real on the sample questions. For every provider in the table, the tests build the model and check the key and package errors. Against a real model, the default `openai` with `gpt-6-luna` and `google_genai` with `gemini-3.5-flash-lite` have each answered the three sample questions end to end: two cited answers on the first search, and the off-topic question rewritten twice before `found: false`. The other providers have not been run against the providers themselves by the kit's authors, so confirm your own key and model id on first use. Only OpenAI is installed by default; the other rows are packages you add yourself.

The grade and rewrite steps are only as good as the model you choose. A small model may grade loosely or rewrite poorly.

### Your own model

Set `MODEL_PROVIDER=custom` and `MODEL_FACTORY=module:function`. The function takes no arguments and returns a LangChain chat model or a LlamaIndex LLM. Put the module in `backend/` (or mount it into `/app` in Docker).

```python
# backend/my_models.py
from langchain_openai import ChatOpenAI


def build_model():
    # Any LangChain chat model works: a different base URL, a local server, a wrapped client.
    return ChatOpenAI(model="<model id>", base_url="http://localhost:11434/v1", api_key="unused")
```

A LlamaIndex LLM works the same way: install `uv sync --extra llamaindex` and return the LLM object. The app wraps it so the graph can call it. Use an LLM that streams asynchronously.

## Configuration

All settings are environment variables, read from `backend/.env`. See `backend/.env.example`.

| Variable | Default | Use |
|---|---|---|
| `MODEL_PROVIDER` | `openai` | One of the values in [Choose a model](#choose-a-model) |
| `MODEL_NAME` | `gpt-6-luna` | Model id from your provider's current list |
| `MODEL_API_KEY` | empty | Key for any provider. `OPENAI_API_KEY` also works for `openai` |
| `MODEL_FACTORY` | empty | With `MODEL_PROVIDER=custom`: `module:function` returning your model |
| `MAX_RETRIES` | `2` | Rewrites before the agent gives up |
| `TOP_K` | `4` | Chunks fetched per search |
| `QDRANT_URL` | `http://qdrant:6333` | Docker Compose reaches Qdrant by its Compose name. Without Docker use `http://localhost:6335` |

CORS allows any origin, which is fine for local development. Set `allow_origins` in `backend/main.py` to your own origins before you expose the server.

## Run without Docker

Needs Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and Docker for Qdrant. On an Intel Mac use the Docker quick start instead: `onnxruntime`, which the embedder needs, has no current build for it.

```bash
docker compose up -d qdrant          # Qdrant on 127.0.0.1:6335
cd backend
cp .env.example .env                 # then set MODEL_API_KEY and MODEL_NAME, and QDRANT_URL=http://localhost:6335
uv sync
uv run uvicorn main:app --port 8000
```

## Tests and linting

```bash
docker compose up -d qdrant
cd backend
uv sync --extra llamaindex
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

52 tests run with no API key and no model download. They need Qdrant, which the command above starts. They use a fake model and a fake embedder that live in `backend/tests/` only. They cover the three paths of the loop (direct, after a rewrite, not found at each retry limit), the routing function, citations, the stream ending with `end` when a node fails, input validation, the missing-key and missing-package errors, and custom models from LangChain and LlamaIndex. Without `--extra llamaindex` one LlamaIndex test is skipped. CI runs the linter, the tests and a secret scan on pull requests and on pushes to `main`.

## Project layout

```text
backend/
  main.py                      app factory, CORS, /health
  app/routers/query.py         POST /api/v1/query/stream
  app/services/graph.py        the LangGraph StateGraph and the routing function
  app/services/streaming.py    one SSE event per finished node
  app/services/retrieval.py    sample documents in Qdrant, search
  app/services/embeddings.py   the local bge embedder
  app/services/prompts.py      grade, rewrite and generate prompts
  app/providers/               registry, LangChain, LlamaIndex and custom providers
  app/data/                    the three sample documents
  tests/                       fake model, fake embedder and tests
```


## What is not included

This is a starter that shows one loop. It answers only from three sample documents and saves nothing. It has no user interface, no document upload, no PDF parsing, no background workers, no conversation history and no authentication.

## Taking it further

To use this for real you would add: a way to upload and parse your own documents, background ingestion, saved agent state and chat history in a database, and user accounts.

## Free kit or full kit

| | This free kit | [LangGraph RAG Agent, PostgreSQL Edition](https://www.boilershelf.com/store/rag-starter-kits/langgraph-rag-agent-postgresql-edition?utm_source=github&utm_medium=readme&utm_campaign=langgraph-rag-minimal) |
|---|---|---|
| Interface | API only | Next.js and TypeScript web app |
| Your documents | Three sample documents | PDF upload processed by a background worker |
| Sources | Numbered citations of the retrieved text | Numbered sources with file, page and passage |
| Chat memory | None | Follow-up questions use earlier turns; state is kept in PostgreSQL |
| Accounts | None | Pro edition adds accounts, an admin area and voice |

The full kit column comes from its product page. Editions differ.

## FAQ
**Does it need an API key?**
Yes, for a real model: set `MODEL_API_KEY` or plug in a local model through `MODEL_FACTORY`. Without a key the app starts and a question returns a clear error. The embedder runs locally.

**What happens when the documents do not contain the answer?**
The agent rewrites the question up to `MAX_RETRIES` times, then returns `found: false` with no citations. It never writes an answer from weak context.

**Can I use my own documents?**
Not out of the box. The starter answers only from its three sample documents, which it loads into Qdrant when the collection is empty. It has no upload, no PDF parsing and no ingestion route.

**Can I use it in a commercial project?**
Yes. It is MIT licensed.

## Learn more
- Guide: [Self-Correcting RAG With LangGraph: Retrieve, Grade, Rewrite, Answer](https://www.boilershelf.com/articles/self-correcting-rag-langgraph?utm_source=github&utm_medium=readme&utm_campaign=langgraph-rag-minimal)
- Full application: [LangGraph RAG Agent, PostgreSQL Edition](https://www.boilershelf.com/store/rag-starter-kits/langgraph-rag-agent-postgresql-edition?utm_source=github&utm_medium=readme&utm_campaign=langgraph-rag-minimal) is paid source code for a complete agent application. A MongoDB edition is also available.
- All kits: [boilershelf.com](https://www.boilershelf.com/?utm_source=github&utm_medium=readme&utm_campaign=langgraph-rag-minimal)

## Contributing
Bug reports and small fixes are welcome. Please open an issue before a large change.

## License

MIT. See [LICENSE](LICENSE).
