"""Serveur MCP qui expose deux tools via le transport streamable-http.

Lancement :  python mcp_server.py        -> http://localhost:8000/mcp
Test       :  npx @modelcontextprotocol/inspector   (Transport : Streamable HTTP, URL : http://localhost:8000/mcp)
"""
import os
from mcp.server.fastmcp import FastMCP

# 0.0.0.0 pour que n8n (dans Docker) puisse joindre le serveur via host.docker.internal
mcp = FastMCP("employees-mcp-server", host=os.getenv("MCP_HOST", "0.0.0.0"), port=int(os.getenv("MCP_PORT", "8000")))

# Petite base de données en mémoire
EMPLOYEES = {
    "mohamed": {"name": "Mohamed", "salary": 12000, "job": "Developer", "seniority": 5, "department": "IT"},
    "rim": {"name": "Rim", "salary": 14000, "job": "Data Scientist", "seniority": 3, "department": "AI"},
    "yassine": {"name": "Yassine", "salary": 9000, "job": "Support Engineer", "seniority": 2, "department": "Support"},
}

@mcp.tool()
def get_employee_info(name: str) -> dict:
    """Get information about an employee (name, salary, job, seniority, department) from his name."""
    print(f"[MCP] get_employee_info({name!r})")
    emp = EMPLOYEES.get(name.strip().lower())
    return emp if emp else {"error": f"Employee '{name}' not found", "known_employees": [e["name"] for e in EMPLOYEES.values()]}

@mcp.tool()
def get_all_employees() -> list[dict]:
    """Get the list of all employees with their salary and job."""
    print("[MCP] get_all_employees()")
    return list(EMPLOYEES.values())

if __name__ == "__main__":
    mcp.run(transport="streamable-http")
