"""Interface web Streamlit du chatbot Agentic RAG.
Lancement : streamlit run app_streamlit.py
"""
import uuid
import streamlit as st
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

st.set_page_config(page_title="Chatbot Agentic RAG", page_icon="🤖")
st.title("🤖 Chatbot Agentic RAG (LangGraph + Ollama)")
st.caption("Pose une question sur LangChain, LangGraph, le RAG ou MCP.")

# Le graphe (et l'index FAISS) n'est construit qu'une seule fois grâce au cache de Streamlit
@st.cache_resource
def get_graph():
    from rag_graph import build_graph
    return build_graph(checkpointer=InMemorySaver())

graph = get_graph()

# Un identifiant de conversation par session de navigateur pour la mémoire du graphe
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []

with st.sidebar:
    st.write("Conversation :", st.session_state.thread_id[:8])
    if st.button("Nouvelle conversation"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()

for role, content, steps in st.session_state.history:
    with st.chat_message(role):
        st.markdown(content)
        if steps:
            st.caption(" → ".join(steps))

if question := st.chat_input("Ta question..."):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.history.append(("user", question, None))
    with st.chat_message("assistant"):
        steps, answer = [], ""
        with st.spinner("L'agent réfléchit..."):
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            # stream_mode="updates" donne la mise à jour de chaque nœud : on affiche le chemin suivi dans le graphe
            for update in graph.stream({"messages": [HumanMessage(question)]}, config, stream_mode="updates"):
                for node, value in update.items():
                    steps.append(node)
                    if value and value.get("messages"):
                        last = value["messages"][-1]
                        if last.type == "ai" and not last.tool_calls:
                            answer = last.content
        st.markdown(answer)
        st.caption(" → ".join(steps))
    st.session_state.history.append(("assistant", answer, steps))
