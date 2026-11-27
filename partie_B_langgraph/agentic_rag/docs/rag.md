# RAG et RAG agentique

Le RAG (Retrieval Augmented Generation) consiste à rechercher des passages pertinents dans une base de connaissances puis à les fournir au LLM comme contexte pour qu'il génère une réponse fondée sur ces sources. Les documents sont découpés en morceaux (chunks), transformés en vecteurs par un modèle d'embeddings et stockés dans une base vectorielle comme FAISS, Chroma ou PGVector.

Dans un RAG classique, la recherche est systématique : chaque question déclenche une recherche, même si elle est inutile. Dans un RAG agentique, la recherche devient un outil (retriever tool) et c'est l'agent qui décide s'il doit chercher, avec quelle requête et combien de fois.

Le RAG agentique avec LangGraph ajoute des étapes de contrôle : un nœud évalue la pertinence des documents récupérés (grade documents). Si les documents ne sont pas pertinents, un nœud reformule la question (rewrite) et l'agent relance la recherche. Sinon, un nœud génère la réponse finale à partir du contexte. Cette boucle d'auto-correction réduit les hallucinations.

Le RAG multimodal indexe aussi des images, des tableaux et des figures, soit en générant une description textuelle de chaque figure, soit avec des embeddings multimodaux comme CLIP.
