"""Agent LangChain qui utilise le serveur MCP via streamable-http.
Prérequis : python mcp_server.py dans un autre terminal.
"""
import asyncio, os
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain.agents import create_agent
from langchain_ollama import ChatOllama

MCP_URL = os.getenv("MCP_URL", "http://localhost:8000/mcp")

async def main():
    # Le client MCP se connecte au serveur et convertit ses tools MCP en tools LangChain
    client = MultiServerMCPClient({"employees": {"url": MCP_URL, "transport": "streamable_http"}})
    tools = await client.get_tools()
    print("Tools MCP chargés :", [t.name for t in tools])
    agent = create_agent(
        model=ChatOllama(model=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"), temperature=0),
        tools=tools,
        system_prompt="You are an HR assistant. Use the MCP tools to answer. Answer in French.",
    )
    for q in ["Quel est le salaire et le poste de Rim ?", "Quel employé a le plus gros salaire ?"]:
        res = await agent.ainvoke({"messages": [{"role": "user", "content": q}]})
        print(f"\n🧑 {q}\n🤖 {res['messages'][-1].content}")

if __name__ == "__main__":
    asyncio.run(main())
