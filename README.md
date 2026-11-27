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
