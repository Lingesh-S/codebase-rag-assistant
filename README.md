# 🧠 Codebase RAG Assistant — AI-Powered Code Explainer

[![CI](https://github.com/Lingesh-S/codebase-rag-assistant/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Lingesh-S/codebase-rag-assistant/actions/workflows/ci.yml)

A Retrieval-Augmented Generation (RAG) pipeline that ingests, indexes and answers questions about software codebases.
Explore your own project files with natural language queries — understand, debug, and document your code effortlessly.


---

## 🎯 Objective

- Loads source files in 30+ languages, notebooks, Markdown and config files
- Splits code along its structure (functions, classes, methods) with exact line numbers
- Indexes chunks incrementally, so re-indexing only touches files that changed
- Retrieves with hybrid search (BM25 + vectors) and optional cross-encoder reranking
- Answers with an LLM that cites the exact `file:line` ranges it used
- Provides a Streamlit chat UI and a terminal CLI

---


## 🔧 Tech Stack
- **Streamlit** — chat UI with streamed answers and expandable sources
- **FastAPI** — HTTP API with background index jobs and answers streamed as server-sent events
- **ChromaDB** — persistent vector store (cosine HNSW), the default with no server needed
- **Qdrant** — optional shared vector store with hybrid dense + keyword search in one query
- **arq + Redis** — optional index worker, so large repositories index outside the API process
- **MCP** — a Model Context Protocol server, so Claude Code, Cursor and other MCP clients can search and read the index
- **fastembed** — ONNX embedding and reranking models on CPU, no PyTorch needed
- **rank-bm25** — keyword search with a code-aware tokenizer
- **Langfuse** — optional traces of every answer, sent over OpenTelemetry
- **LangChain** — document model and language-aware text splitters
- **LLM providers** — Hugging Face Inference Providers, Anthropic Claude, or a local Ollama model



---

## 🏗️ How it works

```text
            ┌──────────────┐   ┌────────────────────────┐   ┌───────────────────────┐
 codebase ─▶│ code_loader  │──▶│ chunker                │──▶│ vector_store.sync()   │
            │ filters,     │   │ Python: AST functions, │   │ content-hash diff:    │
            │ hashes files │   │ classes, methods       │   │ add / update / delete │
            └──────────────┘   │ others: language-aware │   └──────────┬────────────┘
                               │ + File/Symbol header   │              │
                               └────────────────────────┘              ▼
 question ─▶ follow-up rewrite ─▶ dense top-20 ─┐                 ChromaDB
                                  BM25 top-20 ──┴▶ RRF fusion ─▶ (optional) rerank ─▶ top-k
                                                                                          │
                       answer with [n] citations ◀── LLM ◀── grounded prompt with <source> blocks
```

| Stage | What it does |
|---|---|
| Loading | Walks the folder, skips `.git`, virtualenvs, `node_modules`, build output, lock files, binaries and secret files (`.env*`, `secrets.*`, `credentials.*`). |
| Chunking | Python is parsed with `ast` so each function, class or method stays whole; large classes are split per method (`Class.method`). JavaScript, TypeScript and TSX, Java, Go, Rust, C, C++, C#, Ruby, PHP and Kotlin are parsed with tree-sitter (`utils/symbols.py`), so functions, classes and methods get the same treatment (`Class.method`, `Type.Method` for Go receivers). Anything else, or a file that does not parse, uses LangChain's language-aware separators. Each chunk keeps its line range and gets a `File / Symbol` header that is embedded with it. |
| Indexing | Chunk IDs are deterministic and each file's SHA-256 is stored, so rebuilding only re-embeds changed files and removes deleted ones. Changing the embedding model rebuilds the collection automatically. |
| Retrieval | Dense search and BM25 (with camelCase / snake_case splitting and light stemming) are fused with Reciprocal Rank Fusion. An optional cross-encoder reorders the top 10. |
| Agent | In the API's default mode the model calls tools to search, read, list and grep the indexed files and to ask the code graph who calls or uses a name (native tool calling on all three providers), then answers citing the passages it opened. |
| Generation | Retrieved code is wrapped in numbered `<source>` tags, the model is told to treat it as data, cite `[n]`, and say when the context is insufficient. Follow-up questions are rewritten into standalone queries before retrieval. |

---


## 📂 Project Structure

```bash
codebase-rag-assistant/
├── streamlit/app.py         # Streamlit chat UI
├── web/                     # Next.js app: file tree, code viewer, streamed chat with citations
├── api/                     # FastAPI service: repos, index jobs, search, streamed chat
│   └── worker.py            # arq index worker (used when REDIS_URL is set)
├── mcp_server/              # MCP server: index_repo, index_status, search_code, read_file, list_dir, grep, find_references, who_calls
├── rag_pipeline/
│   ├── pipeline.py          # RAGPipeline: index, retrieve, answer
│   ├── agent.py             # tool-calling agent: search_code, read_file, list_dir, grep, find_references, who_calls
│   ├── generator.py         # prompts + Hugging Face / Anthropic / Ollama clients
│   ├── wiki.py              # generated repo wiki: one page per module, diagrams, summaries
│   ├── tracing.py           # Langfuse traces of retrieval, tool calls and model calls
│   └── main.py              # terminal CLI
├── loaders/code_loader.py   # file discovery, filtering, notebook + zip support
├── utils/chunker.py         # AST / tree-sitter / language-aware chunking with line numbers
├── utils/symbols.py         # definitions per file (names, kinds, line ranges) via tree-sitter
├── utils/graph.py           # definitions and references (calls, imports) of one file
├── graph/store.py           # code graph: in memory, or in Postgres when RAG_DATABASE_URL is set
├── embeddings/embedder.py   # fastembed embedding model + cross-encoder reranker
├── vectorstore/vector_store.py  # Chroma collection with incremental sync
├── vectorstore/qdrant_store.py  # Qdrant collection: dense + sparse vectors, hybrid query
├── retriever/code_retriever.py  # BM25 + dense hybrid retrieval, RRF, reranking
├── evaluation/              # labelled questions, retrieval benchmark, agent vs one-shot answer eval
├── tests/                   # pytest suite
├── sample_codebase/         # demo project used by the app, tests and evaluation
├── docker-compose.dev.yml   # Qdrant, Redis and Postgres for local development
├── docker-compose.yml       # the whole app: web, API, worker, Qdrant, Redis, Postgres
├── Dockerfile               # API and worker images (targets api and worker); web/Dockerfile for the app
├── requirements.txt
└── requirements-dev.txt
```

---

## 💻 Installation

Python 3.11 or newer (developed and tested on 3.12).

```bash
git clone https://github.com/Lingesh-S/codebase-rag-assistant.git
cd codebase-rag-assistant
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

**Optional: NVIDIA GPU.** Embedding every chunk is the slowest part of indexing on a CPU. To run it on an NVIDIA GPU (a driver with CUDA 13 support), swap ONNX Runtime for its GPU build after installing the requirements:

```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]==1.31.1"
```

The embedding model and reranker then use the GPU automatically, and fall back to the CPU if CUDA cannot start. The sidebar and the CLI show which one is in use; set `RAG_EMBEDDING_DEVICE=cpu` to force the CPU.

Then configure at least one LLM provider by copying `.env.example` to `.env`:

| Provider | Setting | Default model |
|---|---|---|
| Hugging Face Inference Providers | `HF_TOKEN` (or the older `HUGGINGFACEHUB_API_TOKEN`) | `openai/gpt-oss-120b` |
| Anthropic Claude | `ANTHROPIC_API_KEY` | `claude-opus-5-5` |
| Ollama (local, free) | a running Ollama with a pulled model | first installed model |

Without any provider the app still works in retrieval-only mode and shows the most relevant code.
The first index build downloads the embedding model (~70 MB) once; the optional reranker (~80 MB) downloads the first time it is enabled.

---

## ▶️ How to Use

**Web app**

```bash
streamlit run streamlit/app.py
```

1. Pick a folder path (defaults to `sample_codebase`), a public GitHub repository URL, or upload files / a `.zip` of your project.
2. Click **Build index**. Click it again after editing code: only changed files are re-embedded.
3. Ask questions in the chat. Answers stream in with `[n]` citations; expand **Sources** to see the exact code.

**Terminal**

```bash
python -m rag_pipeline.main --path sample_codebase
python -m rag_pipeline.main --path ../my-project --provider ollama -q "Where is authentication handled?"
```

Options: `--provider {huggingface,anthropic,ollama,none}`, `--model`, `-k`, `--mode {hybrid,dense,bm25}`, `--rerank`, `--rebuild`.

**Web app and terminal on the API**

Both clients can hand indexing and answering to a running API (below) instead of loading the models themselves:

```bash
python -m rag_pipeline.main --api http://127.0.0.1:8000 --path sample_codebase --provider ollama
RAG_API_URL=http://127.0.0.1:8000 streamlit run streamlit/app.py
```

The CLI registers the folder, waits for its index job and asks through `/chat` in agent mode (`--oneshot` for a single retrieval); `--rebuild` and `--mode` only apply to the local index. With `RAG_API_URL` set, the web app indexes folders and GitHub repositories through the API, shows the job's progress, and adds an **Agent mode** switch; file uploads need the in-process mode. Without `--api` or `RAG_API_URL` both work as before, which is what Streamlit Community Cloud uses. The same question gets the same sources from either client. Python code can use the client directly: `api.client.RagClient("http://127.0.0.1:8000")` has `add_repo`, `index`, `wait_for_job`, `search`, `chat_events` (the pipeline's `Step`, `Sources` and `Token` events) and `ask`.

**API**

```bash
python -m api            # http://127.0.0.1:8000, interactive docs at /docs
```

| Endpoint | What it does |
|---|---|
| `POST /repos` | Registers `{"path": "..."}` or `{"github_url": "https://github.com/owner/repo"}` and returns its id |
| `POST /repos/{id}/index` | Starts a background index job (or returns the one already running) |
| `GET /jobs/{job_id}` | Job status, stage and progress (`done` of `total`) |
| `POST /repos/{id}/search` | `{"query": "...", "k": 6}`: ranked passages with file and line numbers |
| `POST /repos/{id}/tools/{name}` | Runs one agent tool (`search_code`, `read_file`, `list_dir`, `grep`, `find_references`, `who_calls`) with its arguments as the JSON body; `?k=` sets the passages for `search_code` |
| `GET /repos/{id}/symbols?name=` | Where a function, class or method is defined (`name` can be `Class.method` or just `method`), with exact line ranges |
| `GET /repos/{id}/symbols/{name}/callers` | Every call of that name: file, line and the definition it sits in |
| `POST /repos/{id}/wiki` | Writes the repo's wiki in the background (a job to poll at `/jobs/{id}`); body `{"provider": "ollama", "model": "..."}` is optional |
| `GET /repos/{id}/wiki` | The wiki's folder and its pages; `GET /repos/{id}/wiki/{page}` returns one page as Markdown |
| `POST /repos/{id}/chat` | `{"question": "...", "history": [...], "mode": "agent"}`: streams `step`, `sources` and `token` events, then `done` or `error`. Add `"thread_id"` to save the question and answer in a thread |
| `GET /repos/{id}/threads`, `POST /repos/{id}/threads` | The saved threads for this repo (newest first), or a new one (`{"title": ""}` takes the first question as its title) |
| `GET /threads/{thread_id}`, `DELETE /threads/{thread_id}` | One thread with its messages and the sources each answer cited, or delete it |
| `GET /auth/me`, `GET /auth/github/login`, `POST /auth/logout` | GitHub sign-in (see below) |

By default `/chat` runs the agent: the model works through the codebase with six tools (`search_code`, `read_file`, `list_dir`, `grep`, and the graph tools `find_references` and `who_calls`, all limited to the indexed files), so it can follow a call from one file into the next. `who_calls` and `find_references` read the code graph, so they list exact call sites (file, line and the calling function), not similar-looking code; asking them again about a caller follows a chain of calls upwards. Each tool call shows up as a step (`Searching: password hashing`, `Reading api/app.py lines 40-80`), the sources are the passages it actually opened and cited, and the answer's `[n]` citations point at them. It stops after 8 tool calls. Models that cannot call tools fall back to a single retrieval, and `"mode": "oneshot"` asks for that directly.

The API, the CLI and the web app give the same folder or GitHub repository the same index, so an index built in one is reused by the others. The API keeps its list of registered repositories in `repos.json` in the clone folder (`RAG_REPO_CACHE`), so they are still there after a restart, with their indexes. The file never holds a GitHub token. To forget a repository, stop the API and delete its entry from the file.

**GitHub sign-in, private repositories and saved threads**

With a GitHub OAuth app configured, the web app shows "Sign in with GitHub". Signed in, you can open private repositories you have access to: the API asks GitHub whether the repository is private, clones it with your token and keeps that index for you alone (other users and signed-out visitors get a 404 for it). Public repositories stay shared. The token lives only in the API's memory for the session (8 hours, or until sign-out or a restart): it is never written to disk, to the clone's `.git/config` or to the logs, and the browser only holds a random session id in an HttpOnly cookie. Git gets the token as an HTTP header through the environment, not on the command line.

To set it up, register an OAuth app at GitHub > Settings > Developer settings > OAuth Apps > New OAuth App, with `http://127.0.0.1:3000` as the homepage URL and `http://127.0.0.1:3000/api/auth/github/callback` as the authorization callback URL (the Next.js app forwards it to the API). Then generate a client secret and set:

```bash
# GITHUB_CLIENT_ID=...
# GITHUB_CLIENT_SECRET=...
# GITHUB_REDIRECT_URI=http://127.0.0.1:3000/api/auth/github/callback   # the default; change it for another host
```

The app asks for the `repo` and `read:user` scopes: GitHub OAuth apps have no read-only scope for private repositories.

Chats in the web app are saved as threads per repository and can be reopened from the picker above the chat, answers and citations included. Threads belong to the signed-in user; with sign-in not configured they belong to the single local user. They are kept in Postgres when `RAG_DATABASE_URL` is set (tables `chat_threads` and `chat_messages`, created on start) and in memory otherwise.

**Repo wiki**

`python -m rag_pipeline.wiki --repo <folder or GitHub URL>` (or `POST /repos/{id}/wiki`) writes one Markdown page per module, meaning each source file that defines something, plus an `index.md`. Every page has a Mermaid diagram of what the module depends on and what uses it, drawn from the code graph; a short summary the LLM writes from the module's code; a table of its definitions; and links to the exact source lines (GitHub blob links for a cloned repo, file links for a folder). The index has a diagram of the whole repo (folders instead of files once there are more than 30 modules). Without a model the pages still list the code and say that no summary was written; a module whose summary fails gets the same note and the rest of the wiki is still written.

The wiki goes to `.repos/wiki/<name>` (set `RAG_WIKI_DIR` or `--out` to change it), outside the indexed repo and outside git. Pick the model with `--provider` and `--model`, or `--provider none` for pages without summaries.

**Tracing (Langfuse)**

With a [Langfuse](https://langfuse.com) project's keys set, every chat, search, tool call and wiki run is sent there as a trace: the retrieval with the passages and scores it returned, each tool call with its arguments and result, and each model call with its messages, reply, time to first token and token counts (when the provider reports them). Answers in one saved thread share a Langfuse session.

```bash
# LANGFUSE_PUBLIC_KEY=pk-lf-...
# LANGFUSE_SECRET_KEY=sk-lf-...
# LANGFUSE_BASE_URL=https://cloud.langfuse.com   # the default (EU); use your region's or self-hosted address
```

Tracing is off unless both keys are set. Traces contain the questions, the answers and the code passages the model read, private repositories included, so point it at a Langfuse project you trust with that code. Spans are sent in the background and an unreachable server never fails or delays an answer. The CLI, the in-process Streamlit app and the MCP server are traced the same way.

**Code graph (Postgres)**

Indexing also records where every function, class and method is defined and what each file calls and imports (Python with `ast`, 11 other languages with tree-sitter). The two graph endpoints above answer "where is X defined" and "who calls X" from that record instead of by text similarity. Names are matched by their last part, so `total` and `Cart.total` both find calls of a method called `total` (and `json.load` counts as a call of `load`).

The graph lives in memory by default. To keep it in Postgres, shared by the API and the worker and updated only for the files that changed:

```bash
docker compose -f docker-compose.dev.yml up -d postgres
# RAG_DATABASE_URL=postgresql://rag:rag@127.0.0.1:5432/rag
```

The Postgres tests run when a database answers at `RAG_TEST_DATABASE_URL` (the same address by default) and are skipped otherwise.

**Index worker (Qdrant + Redis)**

By default index jobs run on threads inside the API and the index is a local Chroma folder. For large repositories, run indexing in a separate worker process instead. Chroma cannot take writes from two processes, so this mode uses Qdrant:

```bash
docker compose -f docker-compose.dev.yml up -d   # Qdrant on 127.0.0.1:6333, Redis on 127.0.0.1:6379, Postgres on 127.0.0.1:5432
```

Then set these in `.env` (or the shell) and start both processes:

```bash
# RAG_VECTOR_STORE=qdrant
# REDIS_URL=redis://127.0.0.1:6379
python -m api.worker     # or: arq api.worker.WorkerSettings
python -m api
```

The API queues each index job in Redis and reads its progress back from there, so `GET /jobs/{job_id}` works as before. Both processes refuse to start in worker mode with `RAG_VECTOR_STORE=chroma`. On this laptop (RTX 4050) the worker indexed `chromadb`'s 2,987 chunks in 27 s while `/health` answered in 6.5 ms (median).

**MCP server (Claude Code, Cursor)**

`mcp_server` exposes the codebase tools over the Model Context Protocol: `index_repo` (a folder path or a public GitHub URL), `index_status`, `search_code`, `read_file`, `list_dir`, `grep`, `find_references` and `who_calls`. Every tool takes an optional `repo` (its id, folder path or GitHub URL), needed once more than one repository is indexed. With `RAG_API_URL` set the tools go through that API, so the MCP server, the web app and the CLI share one set of indexes and give the same sources for the same question; without it the server indexes in its own process.

```bash
python -m mcp_server                                # stdio (what Claude Code and Cursor start)
python -m mcp_server --transport http --port 8001   # streamable HTTP at http://127.0.0.1:8001/mcp
```

Claude Code starts the server from your project's folder, so point `PYTHONPATH` at this repository (adjust the paths; on macOS or Linux the interpreter is `venv/bin/python`):

```bash
claude mcp add codebase-rag --scope user -e PYTHONPATH=C:/path/to/codebase-rag-assistant -- C:/path/to/codebase-rag-assistant/venv/Scripts/python.exe -m mcp_server
```

Add `-e RAG_API_URL=http://127.0.0.1:8000` before `--` to use a running API. Then ask Claude Code to index the project with `index_repo` and search it. In Cursor, add the same command to `.cursor/mcp.json` (or `~/.cursor/mcp.json` for every project):

```json
{
  "mcpServers": {
    "codebase-rag": {
      "command": "C:/path/to/codebase-rag-assistant/venv/Scripts/python.exe",
      "args": ["-m", "mcp_server"],
      "env": {"PYTHONPATH": "C:/path/to/codebase-rag-assistant"}
    }
  }
}
```

---

### Next.js app

`web/` is a browser app on the API with a file tree, a code viewer and a chat that shows each step the agent takes. Clicking a citation or a source opens the file with the cited lines highlighted. It needs Node 22 or newer.

```bash
python -m api                # in one terminal
cd web
npm install                  # first time only
npm run dev                  # http://127.0.0.1:3000
```

Type a folder path on the API's machine or a public GitHub URL to open a repository. The app forwards requests to the API at `RAG_API_URL` (default `http://127.0.0.1:8000`) and listens on `127.0.0.1` only, because the API can read folders on your machine. `npm run build` then `npm start` serves the production build; `npm run lint`, `npm run typecheck` and `npm test` are the checks CI runs.

The same files are available over HTTP: `GET /repos/{id}/files` lists what the index holds and `GET /repos/{id}/file?path=` returns one of those files.

---

## ⚙️ Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Any fastembed text model, e.g. `jinaai/jina-embeddings-v2-base-code` for large codebases |
| `RAG_RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Any fastembed cross-encoder |
| `RAG_EMBEDDING_DEVICE` | `auto` | `auto` uses an NVIDIA GPU when `onnxruntime-gpu` is installed; `cpu` forces the CPU |
| `RAG_PERSIST_DIR` | `chroma_db` | Where the Chroma index is stored |
| `RAG_VECTOR_STORE` | `chroma` | `chroma` (local folder, no server) or `qdrant` (shared server, hybrid search inside Qdrant) |
| `QDRANT_URL` | `http://127.0.0.1:6333` | Qdrant server used when `RAG_VECTOR_STORE=qdrant` |
| `RAG_DATABASE_URL` | unset | Postgres address for the code graph (`postgresql://rag:rag@127.0.0.1:5432/rag` with the dev compose file); unset keeps the graph in memory |
| `REDIS_URL` | unset | Set it to send API index jobs to the worker (`python -m api.worker`); needs `RAG_VECTOR_STORE=qdrant` |
| `RAG_ALLOWED_ROOT` | unset | Restricts the folder-path input (web app and API) to one directory tree. Set this on public deployments. |
| `RAG_REPO_CACHE` | `.repos` | Where the API clones GitHub repositories and keeps its list of registered ones |
| `RAG_API_URL` | unset | Makes the Streamlit app and the MCP server index and answer through a running API instead of in their own process; also tells the Next.js app where the API is |
| `GITHUB_CLIENT_ID`, `GITHUB_CLIENT_SECRET` | unset | Turn on GitHub sign-in and private repositories (see above) |
| `GITHUB_REDIRECT_URI` | `http://127.0.0.1:3000/api/auth/github/callback` | The callback URL registered with the OAuth app; cookies are marked Secure when it is `https` |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | unset | Turn on tracing to Langfuse when both are set (see above) |
| `LANGFUSE_BASE_URL` | `https://cloud.langfuse.com` | The Langfuse server traces go to (`LANGFUSE_HOST` works too) |
| `RAG_WARM_UP` | `1` | `0` skips loading the embedding model and the Ollama model at startup |
| `HF_MODEL`, `ANTHROPIC_MODEL`, `ANTHROPIC_EFFORT`, `OLLAMA_MODEL`, `OLLAMA_HOST` | see `.env.example` | Provider overrides |

---

## 📊 Evaluation

`evaluation/golden_set.json` holds 20 labelled questions about `sample_codebase` (natural-language questions and exact identifier lookups). The benchmark indexes the sample project and scores each retrieval strategy:

```bash
python -m evaluation.evaluate_retrieval
python -m evaluation.evaluate_retrieval --store qdrant   # same benchmark on Qdrant (--qdrant-url :memory: needs no server)
```

Results on the sample project (hit@k = an expected file is in the top k; MRR = mean reciprocal rank):

| Pipeline | hit@1 | hit@3 | MRR |
|---|---|---|---|
| Previous design: 1000-char splits, `all-MiniLM-L6-v2`, dense only | 0.75 | 0.90 | 0.839 |
| Previous splits with `bge-small-en-v1.5` | 0.85 | 1.00 | 0.917 |
| Structure-aware chunks + headers, dense only | 0.90 | 1.00 | 0.950 |
| **Structure-aware chunks + hybrid BM25/dense (default)** | **0.95** | **1.00** | **0.975** |
| Default + cross-encoder reranking | 0.95 | 1.00 | 0.975 |
| Qdrant hybrid (dense + sparse fused in one query) | 1.00 | 1.00 | 1.000 |

Reranking adds no gain on this small, already well-ranked set and costs a few seconds per question on CPU, so it is opt-in (sidebar toggle or `--rerank`). With the weaker `all-MiniLM-L6-v2` embeddings it lifts hybrid MRR from 0.938 to 0.975, so it is worth enabling for large codebases or lighter embedding models. Extend `golden_set.json` with questions about your own code to tune these choices.

**Answers: agent vs one-shot.** `evaluation/agent_questions.json` holds 14 cross-file questions (4 of them who-calls questions whose caller files are checked against the graph in the tests) about this repository and `sample_codebase`, each with the files a good answer must use. The script asks every question in both modes and scores the citations: file recall (how many of those files the answer cites) and citation validity (every `[n]` exists and points at a relevant file).

```bash
python evaluation/evaluate_answers.py                       # Ollama, OLLAMA_MODEL or the first pulled model
python evaluation/evaluate_answers.py --provider anthropic --modes agent --out results.json
```

With `qwen3.5:4b` on Ollama (RTX 4050 laptop):

| Mode | File recall | Valid citations | Seconds per question |
|---|---|---|---|
| One-shot retrieval | 0.62 | 0.63 | 17.4 |
| **Agent (default)** | **0.90** | **0.82** | **13.3** |

**On every push.** CI runs both evals without a language model and fails when a score drops below its floor:

```bash
python evaluation/evaluate_retrieval.py --no-rerank --min-hit1 0.95 --min-mrr 0.975
python evaluation/evaluate_answers.py --provider retrieval --min-recall 0.6 --min-validity 0.45
```

`--provider retrieval` replaces the model with fixed rules: look up the code names in the question in the graph, search for the question, and cite every passage that comes back. The scores therefore measure retrieval, the graph tools and the citation numbering, not how well a model writes, and they are lower than a real model's because nothing is filtered out: about 0.7 file recall and 0.5 valid citations in both modes. They move a little with every change, because this repository is part of what is searched. `--index-dir` keeps the indexes between runs, so only changed files are embedded again.

---

## 🧪 Tests and code style

```bash
pip install -r requirements-dev.txt
pytest              # fast offline suite (fake embeddings, fake LLMs)
pytest -m slow      # end-to-end tests with the real models, and the worker on Redis + Qdrant when they run
ruff check .        # lint (rules in ruff.toml)
ruff format .       # format to the project style (120-character lines)
```

---

## 🐳 Deploy with Docker Compose

`docker-compose.yml` runs the whole app on one machine: the Next.js app, the API, the index worker, Qdrant, Redis and
Postgres, each with a health check and its data in a named volume.

```bash
docker compose up -d --build    # first build takes a few minutes; then open http://127.0.0.1:3000
docker compose ps               # every service should show (healthy)
docker compose logs -f api worker
docker compose down             # stop; add -v to also delete the indexes, clones and database
```

- The app is on `127.0.0.1:3000` and the API on `127.0.0.1:8000` (for the CLI and the MCP server with
  `RAG_API_URL`). Qdrant, Redis and Postgres are not published at all; only the API and the worker reach them.
- Folders to index are mounted read-only at `/workspace`: `RAG_WORKSPACE=/path/to/your/code docker compose up -d`,
  then open `/workspace` (or a folder inside it) in the app. The default is `./sample_codebase`. GitHub repos are
  cloned into the `repos` volume, and the embedding model is downloaded once into the `models` volume.
- The model is the Ollama on the host, reached at `host.docker.internal:11434` (`DOCKER_OLLAMA_HOST` to change it,
  `OLLAMA_MODEL` for the model, default `qwen3.5:4b`). On Linux, start Ollama with `OLLAMA_HOST=0.0.0.0` so
  containers can reach it. `HF_TOKEN` or `ANTHROPIC_API_KEY` in `.env` or the shell use those providers instead.
- Optional, as in the sections above: `GITHUB_CLIENT_ID` / `GITHUB_CLIENT_SECRET` for sign-in (callback
  `http://127.0.0.1:3000/api/auth/github/callback`), `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` for tracing,
  `POSTGRES_PASSWORD` for the database, `RAG_WEB_PORT` / `RAG_API_PORT` for other ports.
- Embeddings run on the CPU inside the containers; the first index of a large repo is slower than on a GPU.

### Public demo

The ports listen on `127.0.0.1`, so on a server the stack stays private until a reverse proxy with HTTPS points at the
web app. With [Caddy](https://caddyserver.com), which gets the certificate itself, the whole `Caddyfile` is:

```text
demo.example.com {
    reverse_proxy 127.0.0.1:3000
}
```

1. Point the domain at the server and open ports 80 and 443 only; leave 3000 and 8000 closed.
2. In `.env`, set `POSTGRES_PASSWORD` before the first start, and `HF_TOKEN` or `ANTHROPIC_API_KEY` if the server has
   no GPU for Ollama.
3. For sign-in, register the OAuth app with `https://demo.example.com/api/auth/github/callback` and set the same address
   as `GITHUB_REDIRECT_URI`; session cookies are then marked Secure.
4. Mount only code that visitors may read: `RAG_WORKSPACE` is open to everyone who can reach the page.

The app has no rate limits, and anyone can index public repos and ask questions without signing in. Set a spending limit
on the model key, or put a password on the proxy (`basic_auth` in Caddy).

---

## ☁️ Deploying on Streamlit Community Cloud

- Main file: `streamlit/app.py`. Choose Python 3.12 under **Advanced settings**.
- Add `HF_TOKEN` (or `ANTHROPIC_API_KEY`) under **Secrets**.
- Set `RAG_ALLOWED_ROOT` to the app folder so visitors cannot index other paths on the server. Uploaded files are indexed in memory per session.

---

## 📜 License

MIT License © 2025 Lingesh S
