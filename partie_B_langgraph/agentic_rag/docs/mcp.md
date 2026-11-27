# Model Context Protocol (MCP)

MCP (Model Context Protocol) est un protocole ouvert proposé par Anthropic en novembre 2024 pour standardiser la façon dont les applications d'IA accèdent à des outils, des ressources et des prompts externes. On le compare souvent à un « port USB-C pour l'IA ».

L'architecture MCP comprend un hôte (l'application d'IA), un client MCP (une connexion par serveur) et des serveurs MCP qui exposent trois types de primitives : les tools (fonctions appelables par le modèle), les resources (données en lecture) et les prompts (modèles de prompts).

MCP supporte plusieurs transports : stdio, pour un serveur lancé comme processus local, et streamable-http, pour un serveur accessible via HTTP (le point d'accès est généralement /mcp). L'ancien transport SSE est remplacé par streamable-http.

En Python, la bibliothèque FastMCP permet de créer un serveur avec le décorateur @mcp.tool(). L'outil MCP Inspector (npx @modelcontextprotocol/inspector) permet de tester un serveur : lister les tools, les appeler et voir les réponses. La bibliothèque langchain-mcp-adapters fournit MultiServerMCPClient qui convertit les tools MCP en tools LangChain utilisables par un agent. n8n propose un nœud « MCP Client Tool » pour brancher un serveur MCP sur un agent IA.
