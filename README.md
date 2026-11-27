# IA-GEN-5 — Agentic AI : LangChain, LangGraph et MCP

TP 5 d'IA générative. Tous les exemples utilisent un **LLM local et gratuit** servi par [Ollama](https://ollama.com) au lieu d'OpenAI.

## Installation
```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
copy .env.example .env
```

## Contenu
| Dossier | Partie |
|---|---|
| `partie_A_langchain/` | Agents LangChain : agent simple, mémoire, tools, DuckDuckGo / Tavily / PythonREPL, middlewares (dynamic model, dynamic prompt, tool error handling, guardrails, Human In The Loop), chatbot RAG agentique |
| `partie_B_langgraph/` | `01_langgraph_bases.ipynb` : state, reducers, arêtes conditionnelles, boucles, routeur LLM, agent ReAct à la main, checkpointer, streaming, interrupt. `02_agentic_rag_langgraph.ipynb` + `agentic_rag/` : chatbot Agentic RAG (retrieve → grade → rewrite → generate), `langgraph.json` pour LangGraph Studio (`langgraph dev`), interface `streamlit run app_streamlit.py` |
| `partie_C_mcp/` | `mcp_server.py` (FastMCP, 2 tools, streamable-http), test avec `npx @modelcontextprotocol/inspector`, `03_mcp_agent.ipynb` et `mcp_agent_client.py` (agent LangChain via `MultiServerMCPClient`), `n8n/` (docker-compose + workflow agent n8n avec MCP Client Tool) |
