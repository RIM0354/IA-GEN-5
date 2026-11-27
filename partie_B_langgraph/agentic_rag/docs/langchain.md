# Agents LangChain

LangChain v1 fournit la fonction create_agent pour créer un agent ReAct. Un agent est composé d'un modèle (le cerveau), d'outils (le corps), d'un prompt système et éventuellement d'une mémoire.

Le pattern ReAct (Reasoning and Acting) alterne raisonnement, action (appel d'un outil) et observation (résultat de l'outil) jusqu'à ce que le modèle puisse produire la réponse finale.

Les middlewares permettent d'intercepter l'exécution de l'agent : before_agent, before_model, after_model, after_agent, wrap_model_call (par exemple pour choisir un modèle dynamiquement), wrap_tool_call (par exemple pour gérer les erreurs des outils) et dynamic_prompt (pour adapter le prompt système au contexte). LangChain fournit des middlewares intégrés comme PIIMiddleware pour détecter les données personnelles et HumanInTheLoopMiddleware pour demander l'approbation d'un humain avant d'exécuter un outil sensible.

Ollama permet d'exécuter des modèles open source en local et gratuitement, comme Qwen2.5 ou Llama 3.2. La classe ChatOllama du paquet langchain-ollama permet de les utiliser dans LangChain, et OllamaEmbeddings fournit des embeddings locaux comme nomic-embed-text.
