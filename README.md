# Textbook KG MCP handoff

This repository contains only the read-only textbook knowledge-graph databases
and the MCP retrieval surface. It does not include textbook PDFs, extraction
sources, private paper data, API credentials, or corpus-building tools.

## Requirements

- Python 3.11 or newer
- `uv` (recommended) or `pip`
- About 2 GB of disk space for the databases, plus the Python environment
- Optional: a local OpenAI-compatible embedding endpoint (Ollama defaults are
  documented in `mcp_server/README.md`)

## Install and run with uv

```sh
cd mcp_server
uv sync --frozen
uv run python server.py
```

The server listens on `http://127.0.0.1:8100/mcp` by default.

## Install and run with pip

```sh
python3 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.txt
.venv/bin/python mcp_server/server.py
```

On Windows, replace `.venv/bin/python` with `.venv\\Scripts\\python.exe`.

## Test

```sh
cd mcp_server
uv run python -m unittest test_citation_rank.py test_retrieval.py
```

Semantic-query tests require the optional embedding endpoint; stored-vector and
lexical retrieval work from the bundled databases.

For configuration and the complete tool list, see `mcp_server/README.md`.
