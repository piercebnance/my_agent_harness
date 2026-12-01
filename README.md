# My Own Agent Harness

Building my own personal agent harness. Built from Python, with Anthropic API as a base. The
main features include web search, reading web pages, and searching and reading from the local knowledgebase.
Also featuring implemented RAG, JSONL run tracing, chat history and memory, and safety controls!

## Dependencies used throughout:
```
-anthropic
-python-dotenv
-requests
-beautifulsoup4
-ddgs
-chromadb
-rank-bm25
-sentence-transformers
-pypdf
-pytest
```

## Setup

From the repository root, install the dependencies and the project into the
active Python environment:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
```

Then start the agent with:

```powershell
python -m harness.cli
```

The editable install makes the `harness` package available regardless of the
current working directory. Use the same Python environment for installation
and for running the agent.
