"""Serveur MCP qui publie l'outil distant `rag_multimodal`.

Derrière l'outil, un agent RAG (graphe LangGraph) enchaîne trois étapes :
  - decrire_photo   : description de la photo jointe par le client (modèle vision Ollama si
                      OLLAMA_VISION_MODEL est défini, sinon description pré-enregistrée)
  - rechercher      : recherche vectorielle des passages des manuels ET des figures (légendes)
  - generer_reponse : réponse fondée sur ces éléments, avec les sources citées (pages et figures).

Lancement : python rag_multimodal_server.py   -> http://localhost:8001/mcp (streamable-http)
"""
import base64, json, os, re
from typing import Optional
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from mcp.server.fastmcp import FastMCP

BASE = Path(__file__).parent
DATA = BASE / "data"
load_dotenv(BASE.parent / ".env")
MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL", "")          # ex. qwen2.5vl:3b (optionnel)
embeddings = OllamaEmbeddings(model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))

# ---------- Indexation multimodale ----------
def load_passages():
    """Découpe chaque manuel en passages (une section '## Page N' = un passage) avec ses métadonnées."""
    docs = []
    for path in sorted((DATA / "manuels").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        produit = text.splitlines()[0].split("—")[-1].strip()
        for sec in re.split(r"\n(?=## )", text)[1:]:
            m = re.match(r"## Page (\d+) — (.+)", sec)
            docs.append(Document(page_content=f"[{produit}] {sec}",
                                 metadata={"manuel": path.name, "page": int(m.group(1)), "titre": m.group(2)}))
    return docs

def load_figures():
    """Chaque figure est indexée par sa légende (le texte décrit l'image), le fichier image est gardé en métadonnée."""
    figs = json.loads((DATA / "figures" / "figures.json").read_text(encoding="utf-8"))
    return [Document(page_content=f["legende"], metadata={k: f[k] for k in ("id", "manuel", "page", "fichier")}) for f in figs]

passages_store = FAISS.from_documents(load_passages(), embeddings)
figures_store = FAISS.from_documents(load_figures(), embeddings)
IMAGES = json.loads((DATA / "images_clients" / "images_clients.json").read_text(encoding="utf-8"))

# ---------- Agent RAG multimodal (graphe LangGraph) ----------
# decrire_photo -> rechercher (passages + figures) -> generer_reponse_sourcee
# Un pipeline explicite est plus fiable qu'une boucle ReAct libre avec un petit modèle local.
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class RAGState(TypedDict, total=False):
    question: str
    image_ref: str
    description_photo: str
    passages: list
    figures: list
    reponse: str

llm = ChatOllama(model=MODEL, temperature=0, num_ctx=8192)

def decrire_photo(state: RAGState):
    """Décrit la photo de l'écran envoyée par le client (modèle vision si disponible, sinon description enregistrée)."""
    ref = state.get("image_ref") or ""
    img = IMAGES.get(ref)
    if not img:
        return {"description_photo": ""}
    if VISION_MODEL:
        try:
            b64 = base64.b64encode((DATA / "images_clients" / img["fichier"]).read_bytes()).decode()
            msg = {"role": "user", "content": [
                {"type": "text", "text": "Décris précisément en français le pictogramme et les voyants visibles sur cet écran d'imprimante."},
                {"type": "image", "source_type": "base64", "data": b64, "mime_type": "image/png"}]}
            return {"description_photo": ChatOllama(model=VISION_MODEL, temperature=0).invoke([msg]).content}
        except Exception as e:
            print("[vision] échec, description enregistrée utilisée :", e)
    return {"description_photo": img["description"]}

def rechercher(state: RAGState):
    """Recherche les passages des manuels et les figures pertinents (la description de la photo enrichit la requête)."""
    requete = state["question"] + " " + state.get("description_photo", "")
    passages = passages_store.similarity_search(requete, k=3)
    figures = figures_store.similarity_search(requete, k=2)
    print("[RAG] passages :", [(d.metadata["manuel"], d.metadata["page"]) for d in passages],
          "| figures :", [d.metadata["id"] for d in figures])
    return {"passages": passages, "figures": figures}

PROMPT = """Tu es l'assistant du service après-vente. Réponds en français à la question du client
en t'appuyant UNIQUEMENT sur les extraits des manuels et les figures ci-dessous.
Explique ce que signifie le problème et donne les étapes à suivre. Cite tes sources entre parenthèses
sous la forme (manuel, page N) et (figure id). Si l'information n'y est pas, dis-le.

Question du client : {question}
{photo}
Extraits des manuels :
{passages}

Figures :
{figures}

Réponse sourcée :"""

def generer_reponse(state: RAGState):
    photo = f"Description de la photo jointe ({state['image_ref']}) : {state['description_photo']}\n" if state.get("description_photo") else ""
    passages = "\n\n".join(f"[{d.metadata['manuel']}, page {d.metadata['page']}]\n{d.page_content}" for d in state["passages"])
    figures = "\n".join(f"[figure {d.metadata['id']}, {d.metadata['manuel']} page {d.metadata['page']}] {d.page_content}" for d in state["figures"])
    rep = llm.invoke(PROMPT.format(question=state["question"], photo=photo, passages=passages, figures=figures)).content
    sources = sorted({f"{d.metadata['manuel']} p.{d.metadata['page']}" for d in state["passages"]} | {f"figure {d.metadata['id']}" for d in state["figures"]})
    return {"reponse": rep + "\n\nSources consultées : " + ", ".join(sources)}

g = StateGraph(RAGState)
g.add_node(decrire_photo); g.add_node(rechercher); g.add_node(generer_reponse)
g.add_edge(START, "decrire_photo"); g.add_edge("decrire_photo", "rechercher")
g.add_edge("rechercher", "generer_reponse"); g.add_edge("generer_reponse", END)
rag_agent = g.compile()

# ---------- Serveur MCP ----------
mcp = FastMCP("sav-rag-multimodal", host=os.getenv("MCP_HOST", "127.0.0.1"), port=int(os.getenv("RAG_MCP_PORT", "8001")))

@mcp.tool()
async def rag_multimodal(question: str, image_ref: Optional[str] = None) -> str:
    """Répond à une question de dépannage à partir des manuels (passages et figures), en tenant compte
    de la photo de l'écran si une référence d'image est fournie. Renvoie une réponse sourcée."""
    print(f"[MCP] rag_multimodal(question={question!r}, image_ref={image_ref!r})")
    res = await rag_agent.ainvoke({"question": question, "image_ref": image_ref or ""})
    return res["reponse"]

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
