import os
import re
from langchain_core.tools import tool
from src.knowledge.loader import KnowledgeLoader


def search_local_kb_tool(loader: KnowledgeLoader):
    @tool
    def search_local_kb(query: str) -> str:
        """检索本地眼科疾病知识库。输入疾病名称或相关关键词（如'糖尿病视网膜病变'、'出血'、'黄斑水肿'），返回疾病信息。"""
        diseases = loader.load_diseases()
        results = []
        for d in diseases:
            if query in d.disease or query in d.category or query in d.disease_en.lower():
                results.append(
                    f"疾病：{d.disease}（{d.disease_en}）\n"
                    f"类别：{d.category}\n"
                    f"风险因素：{', '.join(d.risk_factors) if d.risk_factors else '无'}\n"
                    f"影像表现：{', '.join(d.imaging_findings)}\n"
                    f"鉴别诊断：{', '.join(d.differential) if d.differential else '无'}\n"
                    f"分期标准：{d.severity_grading}\n"
                    f"临床建议：{d.recommendations}"
                )
        if not results:
            for d in diseases:
                for finding in d.imaging_findings:
                    if query in finding:
                        results.append(
                            f"疾病：{d.disease}（{d.disease_en}）\n"
                            f"类别：{d.category}\n"
                            f"影像表现：{', '.join(d.imaging_findings)}\n"
                        )
                        break
                if len(results) > 3:
                    break
        if results:
            return "\n\n---\n\n".join(results[:5])
        return f"未找到与'{query}'匹配的疾病信息。请尝试使用其他关键词。"

    return search_local_kb


def search_literature_tool():
    @tool
    def search_literature(query: str) -> str:
        """检索PubMed医学文献。输入检索关键词，返回相关文献证据摘要。"""
        return (
            f"[文献检索结果 - 关键词: {query}]\n"
            f"注：文献检索功能为Stub实现，后续将接入PubMed Entrez API。\n"
            f"建议参阅相关疾病诊疗指南获取最新证据。"
        )

    return search_literature


def search_guidelines_tool():
    @tool
    def search_guidelines(query: str) -> str:
        """检索临床诊疗指南。输入疾病或症状关键词，返回相关临床指南建议。"""
        return (
            f"[指南检索结果 - 关键词: {query}]\n"
            f"注：指南检索功能为Stub实现，后续将接入公开指南API。\n"
            f"当前系统内置知识库中已包含主要疾病诊疗指南的核心推荐意见。"
        )

    return search_guidelines


def create_knowledge_tools(loader: KnowledgeLoader | None = None) -> list:
    if loader is None:
        loader = KnowledgeLoader()
    from langchain_community.tools.pubmed.tool import PubmedQueryRun
    from langchain_community.tools.ddg_search import DuckDuckGoSearchRun
    return [
        # search_local_kb_tool(loader),
        PubmedQueryRun(),
        DuckDuckGoSearchRun(),
    ]


def _resolve_env_vars(servers: dict) -> dict:
    resolved = {}
    for name, cfg in servers.items():
        resolved[name] = cfg.copy()
        if "env" in cfg:
            resolved_env = {}
            for key, value in cfg["env"].items():
                match = re.match(r"^\$\{(\w+)\}$", value)
                if match:
                    resolved_env[key] = os.environ.get(match.group(1), "")
                else:
                    resolved_env[key] = value
            resolved[name]["env"] = resolved_env
    return resolved


def load_mcp_tools(config: dict) -> list:
    servers = config.get("mcp_servers", {})
    if not servers:
        return []

    resolved = _resolve_env_vars(servers)

    try:
        import asyncio
        from langchain_mcp_adapters.client import MultiServerMCPClient

        async def _load():
            client = MultiServerMCPClient(resolved)
            return await client.get_tools()

        return asyncio.run(_load())
    except Exception:
        return []
