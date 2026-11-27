# LangGraph

LangGraph est une bibliothèque de LangChain pour construire des applications à base d'agents sous forme de graphes. Un graphe est composé d'un état partagé (State), de nœuds (nodes) et d'arêtes (edges).

L'état est généralement défini par un TypedDict. Chaque nœud est une fonction Python qui reçoit l'état courant et renvoie une mise à jour partielle de cet état. Les reducers, comme add_messages ou operator.add, indiquent comment fusionner la mise à jour avec la valeur existante au lieu de l'écraser.

Les arêtes conditionnelles (add_conditional_edges) permettent de choisir dynamiquement le nœud suivant en fonction de l'état. C'est ce mécanisme qui permet de créer des boucles, par exemple la boucle agent → outils → agent du pattern ReAct.

Un checkpointer (InMemorySaver, SqliteSaver, PostgresSaver) sauvegarde l'état après chaque super-étape. Il permet la mémoire conversationnelle grâce au thread_id, la reprise après une interruption (human in the loop avec interrupt et Command(resume=...)) et le « time travel ».

LangGraph Studio est un IDE visuel qui se lance avec la commande `langgraph dev`. Il lit le fichier langgraph.json, affiche le graphe, permet de lancer des exécutions, d'inspecter l'état de chaque nœud et de rejouer une étape.
