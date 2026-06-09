from src.knowledge.loader import KnowledgeLoader
from src.knowledge.tools import create_knowledge_tools, search_local_kb_tool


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
