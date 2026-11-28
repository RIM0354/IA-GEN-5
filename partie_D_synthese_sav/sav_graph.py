"""Orchestrateur LangGraph du service après-vente.

    START -> orchestrateur --(documentation)--> agent_documentaire --+
                 ^      \\--(garantie)------> agent_garantie -------+--> orchestrateur -> END (réponse finale disponible)
                 +--------------------------------------------------+

- L'orchestrateur analyse la demande et choisit UNE catégorie (documentation ou garantie).
- agent_documentaire : agent LangChain dont l'unique outil `rag_multimodal` est distant (serveur MCP, client MCP).
- agent_garantie     : agent LangChain avec l'outil local `consulter_garantie` (registre en lecture seule).
- Après traitement, l'agent rend la main à l'orchestrateur qui termine dès qu'une réponse finale existe.
"""
import os, re
from pathlib import Path
from typing import Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from garantie import consulter_garantie

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
RAG_MCP_URL = os.getenv("RAG_MCP_URL", "http://localhost:8001/mcp")
llm = ChatOllama(model=MODEL, temperature=0, num_ctx=8192)

class SAVState(TypedDict, total=False):
    question: str
    image_ref: Optional[str]
    categorie: Optional[str]
    agent: Optional[str]
    reponse_finale: Optional[str]
    trace: list[str]

class Classification(BaseModel):
    """Catégorie unique de la demande client."""
    categorie: Literal["documentation", "garantie"] = Field(
        description="'garantie' si le client demande si son appareil est sous garantie (souvent avec un numéro de série) ; "
                    "'documentation' pour toute question de dépannage, de voyant, de pictogramme ou d'utilisation.")

ROUTES = {"documentation": "agent_documentaire", "garantie": "agent_garantie"}

# ---------- Orchestrateur ----------
def orchestrateur(state: SAVState):
    trace = state.get("trace", [])
    if state.get("reponse_finale"):                       # retour d'un agent : on termine
        return {"trace": trace + ["orchestrateur : réponse finale disponible -> fin"]}
    c = llm.with_structured_output(Classification).invoke([HumanMessage(
        f"Classe cette demande du service après-vente dans une seule catégorie.\nDemande : {state['question']}")])
    agent = ROUTES[c.categorie]
    return {"categorie": c.categorie, "agent": agent, "trace": trace + [f"orchestrateur : catégorie={c.categorie} -> {agent}"]}

def router(state: SAVState) -> Literal["agent_documentaire", "agent_garantie", "__end__"]:
    return END if state.get("reponse_finale") else state["agent"]

# ---------- Agent documentaire (outil distant via MCP) ----------
# Le client MCP récupère l'outil distant rag_multimodal ; l'agent l'appelle avec des arguments construits
# à partir de l'état (question + référence de photo). On évite ainsi qu'un petit LLM local forme mal
# les arguments de l'appel (types erronés), ce qui rendait l'exécution aléatoire.
_rag_tool = None
async def get_rag_tool():
    global _rag_tool
    if _rag_tool is None:
        client = MultiServerMCPClient({"sav_rag": {"url": RAG_MCP_URL, "transport": "streamable_http"}})
        _rag_tool = {t.name: t for t in await client.get_tools()}["rag_multimodal"]
    return _rag_tool

async def agent_documentaire(state: SAVState):
    tool = await get_rag_tool()
    args = {"question": state["question"]}
    if state.get("image_ref"):
        args["image_ref"] = state["image_ref"]
    out = await tool.ainvoke(args)          # appel via le protocole MCP (streamable-http)
    reponse = out if isinstance(out, str) else "".join(b.get("text", "") for b in out if isinstance(b, dict))
    return {"reponse_finale": reponse,
            "trace": state.get("trace", []) + [f"agent_documentaire : outil MCP rag_multimodal appelé avec {args}"]}

# ---------- Agent garantie (outil local) ----------
garantie_agent = create_agent(llm, tools=[consulter_garantie], system_prompt=(
    "Tu es l'agent garantie du SAV. Extrais le numéro de série de la demande, appelle consulter_garantie, "
    "puis réponds en français : sous garantie ou non, date d'achat et date de fin de garantie. "
    "Si le numéro de série manque, demande-le au client."))

async def agent_garantie(state: SAVState):
    res = await garantie_agent.ainvoke({"messages": [HumanMessage(state["question"])]}, config={"recursion_limit": 10})
    calls = [(tc["name"], tc["args"]) for m in res["messages"] if m.type == "ai" for tc in m.tool_calls]
    return {"reponse_finale": res["messages"][-1].content,
            "trace": state.get("trace", []) + [f"agent_garantie : outils appelés {calls}"]}

# ---------- Graphe ----------
def build_graph(checkpointer=None):
    g = StateGraph(SAVState)
    g.add_node(orchestrateur)
    g.add_node(agent_documentaire)
    g.add_node(agent_garantie)
    g.add_edge(START, "orchestrateur")
    g.add_conditional_edges("orchestrateur", router)
    g.add_edge("agent_documentaire", "orchestrateur")   # l'agent rend la main à l'orchestrateur
    g.add_edge("agent_garantie", "orchestrateur")
    return g.compile(checkpointer=checkpointer)

graph = build_graph()

def extraire_image_ref(texte: str) -> Optional[str]:
    """Utilitaire : repère une référence de photo du type img_xxx dans le texte du client."""
    m = re.search(r"\bimg_[a-z0-9_]+\b", texte)
    return m.group(0) if m else None
