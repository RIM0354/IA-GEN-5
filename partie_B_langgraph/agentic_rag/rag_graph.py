"""Chatbot Agentic RAG construit avec LangGraph (modèle local Ollama).

Graphe :
    START -> generate_query_or_respond --(appel d'outil ?)--> retrieve --> grade_documents
                     |                                                    |            |
                     +--(réponse directe)--> END          (pertinent) generate_answer  (non pertinent) rewrite_question
                                                                         |                         |
                                                                        END        generate_query_or_respond
Le module expose `graph` (sans checkpointer, pour LangGraph Studio) et `build_graph()`.
"""
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.tools import create_retriever_tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain.messages import HumanMessage, SystemMessage
from langgraph.graph import START, END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
EMBED = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
DOCS_DIR = Path(__file__).parent / "docs"

# 1. Base de connaissances : documents Markdown locaux découpés en chunks puis indexés dans FAISS
def build_retriever(k: int = 3):
    docs = [Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
            for p in sorted(DOCS_DIR.glob("*.md"))]
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80).split_documents(docs)
    store = FAISS.from_documents(chunks, OllamaEmbeddings(model=EMBED))
    return store.as_retriever(search_kwargs={"k": k})

retriever_tool = create_retriever_tool(
    build_retriever(),
    name="retrieve_docs",
    description="Recherche dans la documentation du cours sur LangChain, LangGraph, le RAG, le RAG agentique et le protocole MCP.",
)

llm = ChatOllama(model=MODEL, temperature=0, num_ctx=8192)

# 2. Nœud agent : le LLM décide soit d'appeler l'outil de recherche, soit de répondre directement
SYSTEM = ("Tu es un assistant pédagogique. Pour toute question technique sur LangChain, LangGraph, le RAG ou MCP, "
          "appelle l'outil retrieve_docs. Pour une simple salutation ou une question sur la conversation, réponds directement. "
          "Réponds toujours en français.")

def generate_query_or_respond(state: MessagesState):
    response = llm.bind_tools([retriever_tool]).invoke([SystemMessage(SYSTEM)] + state["messages"])
    return {"messages": [response]}

# 3. Nœud d'évaluation : le LLM juge si les documents récupérés sont pertinents (sortie structurée oui/non)
class GradeDocuments(BaseModel):
    """Score binaire de pertinence des documents récupérés."""
    binary_score: Literal["yes", "no"] = Field(description="'yes' si les documents sont pertinents pour la question, sinon 'no'")

GRADE_PROMPT = ("Tu évalues la pertinence d'un document récupéré par rapport à une question.\n"
                "Document :\n{context}\n\nQuestion : {question}\n"
                "Si le document contient des mots-clés ou un sens lié à la question, réponds 'yes', sinon 'no'.")

def _question(state):
    return next(m.content for m in reversed(state["messages"]) if m.type == "human")

def grade_documents(state: MessagesState) -> Literal["generate_answer", "rewrite_question"]:
    question, context = _question(state), state["messages"][-1].content
    # on limite le nombre de reformulations pour éviter une boucle infinie
    rewrites = sum(1 for m in state["messages"] if m.type == "human" and m.additional_kwargs.get("rewritten"))
    if rewrites >= 1:
        return "generate_answer"
    score = llm.with_structured_output(GradeDocuments).invoke(
        [HumanMessage(GRADE_PROMPT.format(question=question, context=context))])
    return "generate_answer" if score.binary_score == "yes" else "rewrite_question"

# 4. Nœud de reformulation : améliore la question quand la recherche n'a rien donné de pertinent
def rewrite_question(state: MessagesState):
    question = _question(state)
    msg = llm.invoke([HumanMessage(
        "Reformule cette question pour améliorer une recherche documentaire. Donne seulement la question reformulée.\n"
        f"Question initiale : {question}")])
    return {"messages": [HumanMessage(msg.content, additional_kwargs={"rewritten": True})]}

# 5. Nœud de génération : réponse finale fondée sur le contexte récupéré, avec les sources
GENERATE_PROMPT = ("Tu es un assistant de question-réponse. Utilise uniquement le contexte suivant pour répondre. "
                   "Si tu ne connais pas la réponse, dis-le. Réponds en français en 3 phrases maximum.\n"
                   "Question : {question}\nContexte : {context}")

def generate_answer(state: MessagesState):
    question, context = _question(state), state["messages"][-1].content
    response = llm.invoke([HumanMessage(GENERATE_PROMPT.format(question=question, context=context))])
    return {"messages": [response]}

# 6. Assemblage du graphe
def build_graph(checkpointer=None):
    g = StateGraph(MessagesState)
    g.add_node(generate_query_or_respond)
    g.add_node("retrieve", ToolNode([retriever_tool]))
    g.add_node(rewrite_question)
    g.add_node(generate_answer)
    g.add_edge(START, "generate_query_or_respond")
    g.add_conditional_edges("generate_query_or_respond", tools_condition, {"tools": "retrieve", END: END})
    g.add_conditional_edges("retrieve", grade_documents)
    g.add_edge("generate_answer", END)
    g.add_edge("rewrite_question", "generate_query_or_respond")
    return g.compile(checkpointer=checkpointer)

# Graphe exporté pour LangGraph Studio (la plateforme fournit elle-même la persistance)
graph = build_graph()
