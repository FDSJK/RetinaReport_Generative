from src.knowledge.loader import KnowledgeLoader
from src.knowledge.tools import create_knowledge_tools, search_local_kb_tool, _resolve_env_vars, load_mcp_tools


def test_search_local_kb_returns_string():
    loader = KnowledgeLoader()
    tool = search_local_kb_tool(loader)
    result = tool.invoke({"query": "糖尿病视网膜病变"})
    assert isinstance(result, str)
    assert len(result) > 0


def test_search_local_kb_no_match():
    loader = KnowledgeLoader()
    tool = search_local_kb_tool(loader)
    result = tool.invoke({"query": "不存在的疾病xyz"})
    assert isinstance(result, str)


def test_create_knowledge_tools_returns_list():
    loader = KnowledgeLoader()
    tools = create_knowledge_tools(loader)
    assert len(tools) >= 2
    tool_names = [t.name for t in tools]
    assert "search_local_kb" in tool_names or "pub_med" in tool_names


def test_resolve_env_vars_replaces_placeholders():
    import os
    os.environ["TEST_MCP_KEY"] = "secret123"
    servers = {
        "test": {
            "transport": "stdio",
            "command": "npx",
            "env": {"API_KEY": "${TEST_MCP_KEY}"}
        }
    }
    resolved = _resolve_env_vars(servers)
    assert resolved["test"]["env"]["API_KEY"] == "secret123"


def test_resolve_env_vars_preserves_literal_values():
    servers = {
        "test": {
            "transport": "stdio",
            "env": {"TIMEOUT": "30"}
        }
    }
    resolved = _resolve_env_vars(servers)
    assert resolved["test"]["env"]["TIMEOUT"] == "30"


def test_resolve_env_vars_no_env_section():
    servers = {"test": {"transport": "stdio"}}
    resolved = _resolve_env_vars(servers)
    assert "env" not in resolved["test"]


def test_load_mcp_tools_empty_config():
    tools = load_mcp_tools({})
    assert tools == []


def test_load_mcp_tools_no_mcp_servers():
    tools = load_mcp_tools({"other": "config"})
    assert tools == []


def test_load_mcp_tools_unavailable_server():
    tools = load_mcp_tools({
        "mcp_servers": {
            "nonexistent": {
                "transport": "stdio",
                "command": "nonexistent-command-xyz",
            }
        }
    })
    assert tools == []
