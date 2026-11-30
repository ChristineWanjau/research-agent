# Tech Comparison Research Agent

A multi-step research agent built with **LangChain**, **LangGraph** and **LangSmith**. Give it a tech comparison question and approve its research plan. It then researches each sub-question in parallel, reads the full source pages, writes a cited Markdown report, reviews its own draft and revises it.

It runs **fully locally** with [Ollama](https://ollama.com), or on free tiers (Groq or Gemini for the model, Tavily for search, DuckDuckGo with no key).

## How it works

```mermaid
flowchart LR
    S([START]) --> P[planner]
    P --> H{{human_review<br/>approve / edit plan}}
    H -->|Send per sub-question| R[researcher ×N<br/>tool calls + RAG]
    R --> W[writer]
    W --> C[critic]
    C -->|rewrite| W
    C -->|research: follow-up questions| R
    C -->|pass or revision cap reached| SR[save_report]
    SR --> E([END])
```

Each **researcher** lets the model choose up to 2 web searches, fetches the full pages behind the results, splits and embeds them locally, and passes only the most relevant passages to the writer.

## What each tool does here

### LangChain: models, tools and retrieval

| Feature | Where |
|---|---|
| `init_chat_model`: one call for Groq, Gemini or Ollama | `llm.py` |
| Automatic fallback to a backup provider on errors such as rate limits | `llm.py` (`WithFallback`) |
| Structured output: planner returns `Plan`, critic returns `Critique` | `graph.py`, `state.py` |
| `ChatPromptTemplate` prompts | `graph.py` |
| Search as a `@tool`; the model chooses its own queries | `search.py`, `graph.py` |
| RAG: text splitter, `OllamaEmbeddings`, `InMemoryVectorStore` | `rag.py` |
| Optional SQLite response cache for development | `cache.py` |

### LangGraph: the workflow

| Feature | Where |
|---|---|
| Typed `StateGraph` state with a reducer | `findings` merges results from parallel researchers |
| Parallel fan-out with `Send` | One researcher per sub-question, capped by `MAX_CONCURRENCY` |
| Human-in-the-loop with `interrupt()` | Run pauses after planning; resume with `Command(resume=...)` |
| Conditional edges and cycles | Critic routes to writer, researchers or save, with a revision cap |
| Persistence | `SqliteSaver`: resume a paused run by thread id, even after a restart |
| Streaming | CLI and Streamlit show each node as it finishes |
| LangGraph Studio | `langgraph.json` + `uv run langgraph dev` |

### LangSmith: tracing

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to record every run, including each node's inputs, outputs, latency and token usage. Tests never send traces.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```zsh
uv sync
cp .env.example .env
```

**Fully local (default in this guide):**

```zsh
ollama pull qwen3:8b            # chat model
ollama pull nomic-embed-text    # embeddings for RAG
```

Then set `LLM_PROVIDER=ollama` and `LLM_MODEL=qwen3:8b` in `.env`.

**Hosted free tiers instead:** set `LLM_PROVIDER=groq` with a key from [console.groq.com](https://console.groq.com). Add `GOOGLE_API_KEY` from [aistudio.google.com](https://aistudio.google.com) to enable the Gemini fallback, and `TAVILY_API_KEY` from [tavily.com](https://tavily.com) for better search. RAG still needs Ollama running for embeddings; set `RAG=false` otherwise.

## Run

```zsh
# CLI
uv run research-agent "LangGraph vs CrewAI for multi-agent apps"
uv run research-agent --thread <id>        # resume a paused run

# Streamlit UI
uv run streamlit run app.py

# LangGraph Studio
uv run langgraph dev

# Tests (fake LLM, search and embeddings; no keys or Ollama needed)
uv run pytest
uv run pytest -m live                      # real APIs, uses free quota
```

Reports are saved to `reports/<question>.md`. See [reports/sample-report.md](reports/sample-report.md).

A full run with `qwen3:8b` and RAG takes about 5 minutes on a laptop. To speed it up, lower `RETRIEVAL_K`, set `RAG=false` or set `RESEARCH_TOOL_CALLS=0`.

## Configuration

All settings live in `.env` (see `.env.example`).

| Setting | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` / `LLM_MODEL` | `groq` / `llama-3.3-70b-versatile` | Main model (`groq`, `gemini` or `ollama`) |
| `CRITIC_MODEL` | `llama-3.1-8b-instant` | Separate critic model (Groq only) |
| `FALLBACK_PROVIDER` / `FALLBACK_MODEL` | `gemini` / `gemini-2.5-flash` | Backup when the main provider fails; only used if its key is set |
| `RESEARCH_TOOL_CALLS` | `2` | Searches the researcher may choose per sub-question (`0` = search the sub-question as written) |
| `RAG` | `true` | Fetch full pages and retrieve relevant passages |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `RETRIEVAL_K` | `4` | Passages per sub-question |
| `LLM_CACHE` | `false` | Cache model responses on disk (development only) |
| `MAX_REVISIONS` / `PASS_SCORE` | `2` / `7` | Revision cap and critic score needed to pass |
| `MAX_RESULTS` / `MAX_CONCURRENCY` | `3` / `2` | Search results per query, parallel researchers |

Every new feature falls back to the simpler behaviour if it fails. If the model makes no tool calls, the researcher searches the sub-question directly. If a page can't be fetched or Ollama isn't running, the writer gets the search snippets.

## Project layout

```
src/research_agent/
  config.py   settings from .env
  llm.py      chat models via init_chat_model, with provider fallback
  search.py   Tavily → DuckDuckGo search, and the web_search tool
  rag.py      page fetching, chunking, embeddings and retrieval
  cache.py    optional SQLite cache for model responses
  state.py    graph state, Plan and Critique schemas
  graph.py    prompts, nodes, routing and build_graph()
  cli.py      command-line front end
  studio.py   entry point for LangGraph Studio
app.py        Streamlit front end
tests/        tests with fake models, search and embeddings
```
