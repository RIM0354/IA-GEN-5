# Agent n8n client du serveur MCP (streamable-http)

## 1. Lancer les services sur le PC
```bash
ollama serve                      # si Ollama ne tourne pas déjà
python ../mcp_server.py           # serveur MCP sur http://localhost:8000/mcp
docker compose up -d              # n8n sur http://localhost:5678
```

## 2. Construire l'agent dans n8n (à faire dans l'interface)
1. Ouvrir http://localhost:5678 et créer le compte propriétaire local (gratuit).
2. **Workflows → Import from File** → `workflow_agent_mcp.json`.
   Le workflow contient : *When chat message received* → *AI Agent*, avec en sous-nœuds *Ollama Chat Model*, *Simple Memory* et *MCP Client*.
3. Sur le nœud **Ollama Chat Model** : créer un credential *Ollama* avec la Base URL `http://host.docker.internal:11434` et choisir le modèle `qwen2.5:3b`.
4. Sur le nœud **MCP Client** : vérifier *Endpoint* = `http://host.docker.internal:8000/mcp`, *Server Transport* = **HTTP Streamable**, *Authentication* = None, *Tools to include* = All.
5. Cliquer **Open chat** et demander : « Quel est le salaire de Rim ? ». Dans les logs de l'agent on voit l'appel au tool `get_employee_info` du serveur MCP.

> Si Windows demande d'autoriser Python dans le pare-feu au lancement du serveur MCP, accepter (réseau privé) pour que le conteneur n8n puisse le joindre.

Sans Docker : `npx n8n` fonctionne aussi ; remplacer alors `host.docker.internal` par `localhost`.
