"""Serveur MCP qui publie l'outil distant `rag_multimodal`.

Derrière l'outil, un agent RAG (LangChain) dispose de trois outils internes :
  - rechercher_passages : recherche vectorielle dans les manuels (texte découpé par page)
  - rechercher_figures  : recherche vectorielle dans les légendes des figures des manuels
  - decrire_photo       : description de la photo jointe par le client (modèle vision Ollama si
                          OLLAMA_VISION_MODEL est défini, sinon description pré-enregistrée)
Il s'appuie sur ces éléments pour produire une réponse sourcée (pages et figures citées).

Lancement : python rag_multimodal_server.py   -> http://localhost:8001/mcp (streamable-http)
"""
import base64, json, os, re
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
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

# ---------- Outils de l'agent RAG ----------
@tool
def rechercher_passages(requete: str) -> str:
    """Recherche les passages des manuels les plus pertinents pour la requête."""
    docs = passages_store.similarity_search(requete, k=3)
    return "\n\n".join(f"(source : {d.metadata['manuel']}, page {d.metadata['page']})\n{d.page_content}" for d in docs)

@tool
def rechercher_figures(requete: str) -> str:
    """Recherche les figures des manuels (schémas, tableaux de pictogrammes) les plus pertinentes pour la requête."""
    docs = figures_store.similarity_search(requete, k=2)
    return "\n".join(f"(figure {d.metadata['id']}, {d.metadata['manuel']} page {d.metadata['page']}) {d.page_content}" for d in docs)

@tool
def decrire_photo(image_ref: str) -> str:
    """Décrit la photo de l'écran de l'appareil envoyée par le client, à partir de sa référence (ex. img_px200_01)."""
    img = IMAGES.get(image_ref)
    if not img:
        return f"Aucune photo trouvée pour la référence {image_ref}."
    if VISION_MODEL:
        try:
            b64 = base64.b64encode((DATA / "images_clients" / img["fichier"]).read_bytes()).decode()
            vlm = ChatOllama(model=VISION_MODEL, temperature=0)
            msg = {"role": "user", "content": [
                {"type": "text", "text": "Décris précisément en français le pictogramme et les voyants visibles sur cet écran d'imprimante."},
                {"type": "image", "source_type": "base64", "data": b64, "mime_type": "image/png"}]}
            return f"Description de la photo {image_ref} (modèle vision {VISION_MODEL}) : " + vlm.invoke([msg]).content
        except Exception as e:
            print("[vision] échec, on utilise la description enregistrée :", e)
    return f"Description de la photo {image_ref} : {img['description']}"

rag_agent = create_agent(
    model=ChatOllama(model=MODEL, temperature=0, num_ctx=8192),
    tools=[decrire_photo, rechercher_passages, rechercher_figures],
    system_prompt=(
        "Tu es l'agent RAG documentaire du SAV. Étapes : 1) si une référence de photo est fournie, appelle decrire_photo ; "
        "2) appelle rechercher_passages et rechercher_figures avec les mots-clés de la question et de la photo ; "
        "3) réponds en français uniquement à partir des éléments trouvés, en citant les sources sous la forme "
        "(manuel, page N) et (figure id). Si l'information n'est pas dans les manuels, dis-le."),
)

# ---------- Serveur MCP ----------
mcp = FastMCP("sav-rag-multimodal", host=os.getenv("MCP_HOST", "127.0.0.1"), port=int(os.getenv("RAG_MCP_PORT", "8001")))

@mcp.tool()
async def rag_multimodal(question: str, image_ref: str = "") -> str:
    """Répond à une question de dépannage à partir des manuels (passages et figures), en tenant compte
    de la photo de l'écran si une référence d'image est fournie. Renvoie une réponse sourcée."""
    print(f"[MCP] rag_multimodal(question={question!r}, image_ref={image_ref!r})")
    content = question + (f"\nRéférence de la photo jointe : {image_ref}" if image_ref else "")
    res = await rag_agent.ainvoke({"messages": [{"role": "user", "content": content}]}, config={"recursion_limit": 14})
    return res["messages"][-1].content

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
