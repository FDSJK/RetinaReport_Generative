# MCP Client 集成 — 实现计划

> **Goal:** 用标准 MCP 协议动态连接外部工具（PubMed 文献检索、网络搜索等），替换现有硬编码的 `PubmedQueryRun` / `DuckDuckGoSearchRun`，让 risk_assessor agent 可以灵活接入任意 MCP 服务器。

> **Scope:** 仅 Client 方向（消费外部 MCP 工具），不对外暴露 MCP Server。

---

## 变更文件清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `config.yaml` | 修改 | 新增 `mcp_servers` 配置段 |
| `src/knowledge/tools.py` | 修改 | 新增 `load_mcp_tools()` 函数 |
| `main.py` | 修改 | MCP 工具初始化流程 |
| `requirements.txt` | 修改 | 新增 `langchain-mcp-adapters` |
| `.env` | 修改 | 新增 MCP 工具所需 API key |

---

## 设计要点

1. **与现有工具共存** — `load_mcp_tools()` 返回标准 LangChain 工具，与 `create_knowledge_tools()` 合并传入 agent
2. **连接失败降级** — MCP 服务不可用时，自动回退到现有 stub 实现（`PubmedQueryRun` + `DuckDuckGoSearchRun`）
3. **敏感信息隔离** — API key 通过 `${KEY}` 占位符从 `.env` 注入，不写入 `config.yaml`
4. **Agent 透明** — `risk_assessor.py` 无需任何修改，工具通过参数注入

---

## Task 1: 配置文件扩展

**文件:** `config.yaml`、`.env`

在 `config.yaml` 末尾新增 `mcp_servers` 配置：

```yaml
mcp_servers:
  pubmed:
    transport: stdio
    command: npx
    args: ["-y", "@anthropic/mcp-server-pubmed"]
  web_search:
    transport: stdio
    command: npx
    args: ["-y", "@anthropic/mcp-server-brave-search"]
    env:
      BRAVE_API_KEY: ${BRAVE_API_KEY}
```

在 `.env` 中新增：
```
BRAVE_API_KEY=your_brave_api_key_here
```

---

## Task 2: MCP 工具加载

**文件:** `src/knowledge/tools.py`

新增 `load_mcp_tools()` 函数：

```python
import os
import re
from langchain_mcp_adapters.client import MultiServerMCPClient


def _resolve_env_vars(servers: dict) -> dict:
    resolved = {}
    for name, cfg in servers.items():
        resolved[name] = cfg.copy()
        if "env" in cfg:
            resolved_env = {}
            for key, value in cfg["env"].items():
                # 解析 ${VAR_NAME} 占位符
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
        client = MultiServerMCPClient(resolved)
        return client.get_tools()
    except Exception:
        return []
```

---

## Task 3: 主流程改造

**文件:** `main.py`

修改工具加载逻辑：

```python
# 修改前：
tools = create_knowledge_tools(loader)

# 修改后：
mcp_tools = load_mcp_tools(config)
if mcp_tools:
    tools = mcp_tools
else:
    tools = create_knowledge_tools(loader)
```

---

## Task 4: 依赖更新

**文件:** `requirements.txt`

新增：
```
langchain-mcp-adapters>=0.1.0
```

---

## 降级策略

```
load_mcp_tools(config)
  ├─ 没有配置 mcp_servers → 返回空列表 → 降级到 create_knowledge_tools()
  ├─ 有配置但连接失败   → 返回空列表 → 降级到 create_knowledge_tools()
  └─ 连接成功           → 返回 MCP 工具列表 → 传给 risk_agent
```

---

## 验证方式

```bash
pip install -r requirements.txt
python -c "
from src.utils.config import load_config
from src.knowledge.tools import create_knowledge_tools, load_mcp_tools
config = load_config()
tools = load_mcp_tools(config) or create_knowledge_tools()
print(f'加载 {len(tools)} 个工具:', [t.name for t in tools])
"
```
