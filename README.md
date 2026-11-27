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
| `partie_D_synthese_sav/` | Synthèse SAV : orchestrateur LangGraph (`sav_graph.py`) qui classe la demande et route vers `agent_documentaire` (outil distant `rag_multimodal` publié par le serveur MCP `rag_multimodal_server.py`, agent RAG sur passages + figures des manuels et photo client) ou `agent_garantie` (outil local `consulter_garantie`, registre SQLite en lecture seule). Démo dans `04_synthese_sav.ipynb` |

## Ce qui demande une action manuelle
- **Tavily** : créer une clé gratuite sur tavily.com et la mettre dans `.env` (sinon la cellule est ignorée).
- **LangGraph Studio** : `langgraph dev` puis connexion avec un compte LangSmith gratuit.
- **n8n** : importer le workflow et créer le credential Ollama dans l'interface (voir `partie_C_mcp/n8n/README.md`).
- **MCP Inspector** : `npx @modelcontextprotocol/inspector` (interface web à manipuler).
