# 超广角眼底检查报告生成系统 — 设计文档

## 概述

基于 LangGraph 多 Agent 流水线，输入双眼超广角眼底图像及病灶检测数据（结构化 JSON），自动生成专业眼科临床报告。支持云端/本地多模态模型切换、自动/半自动两种工作模式，输出 Markdown + PDF 双格式。

---

## 一、交付形态

| 项目 | 决策 |
|------|------|
| 使用方式 | 命令行工具/本地脚本 |
| 多模态模型 | 云端 API + 本地模型，均需支持，通过配置切换 |
| 输出格式 | Markdown 文本 + PDF 文档 |
| 疾病覆盖 | 构建完整眼科疾病知识库（约 20+ 种疾病） |
| 病灶检测输入 | 结构化 JSON |
| 分歧处理 | 并行呈现 + 标注定性分歧 |
| 工作模式 | 支持 `--mode auto`（全自动）和 `--mode review`（半自动确认） |

---

## 二、整体架构

### LangGraph StateGraph 流水线

```
CLI 入口
  │ (image_paths + detection.json + --mode auto|review)
  ▼
┌─────────────────────────────────────────────────┐
│              LangGraph StateGraph                │
│                                                  │
│  image_analyzer ──▶ lesion_comparator            │
│                              │                   │
│                              ▼                   │
│                        risk_assessor             │
│                     (Tool-Calling Agent)         │
│                              │                   │
│                              ▼                   │
│                       report_generator           │
│                              │                   │
│                     ┌────────┴─────────┐        │
│                     ▼                  ▼        │
│               [auto mode]      [review mode]    │
│                     │                  │        │
│                     ▼                  ▼        │
│               pdf_renderer      review_gate     │
│                                  │              │
│                           (用户确认后)            │
│                                  │              │
│                                  ▼              │
│                             pdf_renderer        │
└─────────────────────────────────────────────────┘
```

### 节点职责

| 节点 | 职责 | 输入 | 输出 |
|------|------|------|------|
| `image_analyzer` | 调用多模态模型分析双眼 UWF 图像 | 图像路径列表 | 影像所见定性描述（无定量） |
| `lesion_comparator` | 对比模型定性分析与检测定量数据，标注定性分歧 | 分析结果 + 检测 JSON | 带分歧标注的综合发现 |
| `risk_assessor` | Tool-Calling Agent：检索知识库+文献+指南，评估疾病风险 | 综合发现 | 疾病风险评估 + 分级临床建议 |
| `report_generator` | 按模板组装完整 Markdown 报告 | 所有上游结果 | Markdown 报告 |
| `review_gate` | 半自动模式：展示草稿，等待用户确认 | 草稿报告 | 确认后继续 |
| `pdf_renderer` | 将 Markdown 渲染为 PDF | Markdown | PDF 文件 + Markdown 文件 |

### StateGraph 共享状态

```python
class ReportState(TypedDict):
    image_paths: dict          # {"OD": "path/to/od.jpg", "OS": "path/to/os.jpg"}
    detection_data: dict       # 病灶检测 JSON
    mode: str                  # "auto" | "review"
    
    # 中间结果
    image_findings: dict       # {"OD": "定性描述", "OS": "定性描述"}
    lesion_comparison: dict    # 综合发现 + 分歧标注
    risk_assessment: dict      # {"diseases": [...], "recommendations": [...]}
    
    # 输出
    report_markdown: str
    report_pdf_path: str
```

---

## 三、多模态模型抽象层

### 工厂模式 + 统一接口

```python
class VisionModelProvider:
    """多模态模型统一接口"""
    def analyze(self, image_paths: list[str], prompt: str) -> str: ...

class CloudVisionProvider(VisionModelProvider):
    """GPT-4o / Claude / Gemini / DeepSeek 等云端模型"""

class LocalVisionProvider(VisionModelProvider):
    """Ollama / vLLM 等本地模型（OpenAI 兼容 API）"""
```

### 配置 (config.yaml)

```yaml
vision:
  provider: cloud           # cloud | local
  cloud:
    model: deepseek-chat
    model_provider: deepseek
    max_images_per_request: 10
  local:
    model: qwen2-vl-7b
    base_url: http://localhost:11434/v1
    api_key: ollama
```

- 统一通过 LangChain `init_chat_model` 创建实例
- 图像 base64 编码传入（兼容主流多模态模型）
- 支持不同模型的 prompt 模板适配

---

## 四、眼科知识引擎

### 架构

```
risk_assessor Agent (LangGraph ToolNode)
      │
      ├── search_local_kb(query)         # 本地 YAML 知识库检索（必需）
      ├── search_literature(query)       # PubMed Entrez API 文献检索（初期 stub）
      └── search_guidelines(query)       # 临床诊疗指南检索（初期 stub）
```

> 注：`search_literature` 和 `search_guidelines` 初期以 stub 形式实现（返回预设模板），后续可接入真实 API。`check_drug_interactions` 作为 Phase 2 功能暂不纳入本次实现。

### 本地知识库结构

```
knowledge/
├── diseases/                    # 每种疾病一个 YAML
│   ├── diabetic_retinopathy.yaml
│   ├── amd.yaml                 # 年龄相关性黄斑变性
│   ├── rvo.yaml                 # 视网膜静脉阻塞
│   ├── rao.yaml                 # 视网膜动脉阻塞
│   ├── pathologic_myopia.yaml   # 病理性近视
│   ├── retinal_detachment.yaml  # 视网膜脱离
│   ├── glaucoma.yaml            # 青光眼
│   ├── hypertensive_retinopathy.yaml
│   ├── csr.yaml                 # 中心性浆液性视网膜病变
│   ├── uveitis.yaml
│   ├── vitreous_hemorrhage.yaml
│   ├── retinal_tear.yaml
│   ├── cnv.yaml                 # 脉络膜新生血管
│   ├── coats_disease.yaml
│   ├── retinal_vasculitis.yaml
│   ├── optic_neuropathy.yaml
│   └── ...（约 20+ 种）
├── normal.yaml                  # 正常眼底参考
└── uncertainty_rules.yaml       # 不确定性术语规则
```

### 疾病知识条目格式

```yaml
# knowledge/diseases/diabetic_retinopathy.yaml
disease: 糖尿病视网膜病变
disease_en: Diabetic Retinopathy
category: 血管性疾病
risk_factors: [糖尿病史, 高血压, 高血脂]
imaging_findings:
  - 微动脉瘤
  - 视网膜出血（点片状/火焰状）
  - 硬性渗出
  - 棉绒斑
  - 静脉串珠
  - IRMA（视网膜内微血管异常）
  - 新生血管
  - 玻璃体积血
  - 视网膜前出血
lesion_triggers:
  hemorrhage_count:
    threshold: 5
    description: "≥5 处出血灶提示至少中度NPDR"
  microaneurysm_count:
    threshold: 5
    description: "≥5 处微动脉瘤提示DR可能"
  hard_exudate_count:
    threshold: 5
    description: "≥5 处硬性渗出提示DR可能"
  neovascularization_present:
    description: "新生血管存在提示PDR"
differential:
  - 视网膜静脉阻塞
  - 高血压视网膜病变
  - 放射性视网膜病变
severity_grading:
  轻度NPDR: 仅有微动脉瘤
  中度NPDR: 介于轻度和重度之间（微动脉瘤+出血+渗出，未达4-2-1标准）
  重度NPDR: "4-2-1规则：任一象限>20处视网膜内出血，或≥2象限静脉串珠，或≥1象限显著IRMA"
  PDR: 新生血管 / 玻璃体积血 / 视网膜前出血
recommendations:
  - recommendation: 建议行OCT检查评估黄斑水肿
    level: B
    source: 中国DR诊疗指南(2024)
  - recommendation: 建议行FFA检查明确无灌注区范围
    level: A
    source: 中国DR诊疗指南(2024)
  - recommendation: 若OCT确认黄斑水肿，考虑抗VEGF治疗（雷珠单抗/阿柏西普/康柏西普）
    level: B
    source: Protocol T / 中国DME诊疗共识
  - recommendation: 若达重度NPDR或PDR，建议行全视网膜光凝（PRP）
    level: A
    source: ETDRS / 中国DR诊疗指南(2024)
  - recommendation: 建议内分泌科会诊，严格控制血糖（HbA1c<7%）、血压（<130/80mmHg）、血脂
    level: A
    source: DCCT/UKPDS
  - recommendation: 眼科定期随访（轻度3-6月，中度1-3月，重度/PRP后1月内）
    level: B
    source: 中国DR诊疗指南(2024)
```

### 不确定性规则

```yaml
# knowledge/uncertainty_rules.yaml
# 多模态模型定性分析 vs 病灶检测定量数据 分歧规则

model_positive_detection_negative:
  # 模型提示某病变存在，但检测无数据
  description: "影像分析提示{lesion}样改变，检测未见明显定量异常"
  terminology: "可疑"
  suggestion: "建议随访观察或进一步检查确认"

detection_positive_model_negative:
  # 检测有定量数据，但模型未提及
  description: "检测提示{count}处{lesion}，影像分析未见明显对应改变"
  terminology: "请结合临床"
  suggestion: "建议结合临床判断"

# 定性分歧标注（不对比数量）
qualitative_only:
  agreed: "无分歧"
  conflict: "影像分析提示{model_finding}，检测未见明显{lesion}——可疑"
```

---

## 五、报告模板

### 设计原则

- **结论先行**：关键发现前置，一眼看到核心结论
- **简洁精炼**：每条描述 ≤3 句，临床建议每条 ≤1 行
- **层级分明**：通过标题、表格、符号高亮分层
- **证据标注**：临床建议标注证据等级（A/B/C）

### 报告结构

```markdown
# 超广角眼底检查报告

**检查日期**：YYYY-MM-DD（可通过 CLI `--exam-date` 指定，默认当日）　**报告日期**：自动生成当日

---

## 影像所见

| | OD（右眼） | OS（左眼） |
|---|---|---|
| 超广角眼底像 | [图像] | [图像] |

> 影像所见 — 仅定性描述，不作定量判断

**OD（右眼）**：后极部散在点片状出血，颞侧可见硬性渗出灶，红外像提示黄斑区囊样水肿样改变。周边部未见明显异常。

**OS（左眼）**：黄斑区局限性浆液性脱离样改变，余后极部及周边部未见明显异常。

---

## 关键发现

> **OD**：中重度非增殖性糖尿病视网膜病变（NPDR）
> **OS**：中心性浆液性脉络膜视网膜病变（CSR）待排

---

## 病灶检测数据

| 检测指标 | OD | OS |
|---------|----|----|
| 出血灶（处） | 15 | 2 |
| 微动脉瘤（个） | 23 | 1 |
| 硬性渗出（处） | 8 | 0 |
| 棉绒斑（处） | 1 | 0 |
| 新生血管 | — | — |

> ⚠ **定性分析分歧**：
> *   OD：出血灶——检测与影像分析所见一致
> *   OS：影像分析提示黄斑区渗出样改变，检测未见明显渗出灶——可疑

---

## 疾病风险评估

### OD：糖尿病视网膜病变

| | |
|---|---|
| **风险因素** | 糖尿病史、高血压 |
| **分期评估** | 中重度 NPDR（出血灶 15 处，微动脉瘤 23 个，未达 4-2-1 重度标准） |
| **黄斑水肿风险** | 高（出血近黄斑区，红外像提示 CME 样改变） |
| **5 年进展为 PDR 风险** | 约 25%（基于 ETDRS 数据） |

**鉴别诊断**：
*   视网膜静脉阻塞（CRVO）：出血呈火焰状全象限分布，需结合 FFA 明确
*   高血压视网膜病变：需结合血压控制情况

### OS：CSR 待排

| | |
|---|---|
| **影像依据** | UWF 像示黄斑区局限性浆液性脱离样改变 |
| **风险因素** | 需结合病史（是否使用糖皮质激素、精神压力等） |
| **进展风险** | 多数 CSR 可自行吸收，少数可发展为慢性 CSR 或 CNV |

---

## 临床建议

| # | 建议 | 等级 | 依据 |
|---|------|------|------|
| 1 | OCT + OCTA 检查，明确黄斑水肿及微血管状态 | B | 中国 DR 诊疗指南(2024) |
| 2 | FFA 检查，评估无灌注区范围，鉴别 CRVO | A | 中国 DR 诊疗指南(2024) |
| 3 | 若 OCT 确认 CME，行抗 VEGF 治疗（雷珠单抗/阿柏西普） | B | Protocol T 研究 |
| 4 | 严格血糖控制，HbA1c < 7%；血压 < 130/80 mmHg | A | DCCT / UKPDS |
| 5 | 内分泌科会诊，综合管理代谢指标 | A | ADA 指南 |
| 6 | 眼科随访：OD 1-3 月内复查；OS 3 月内复查（若 CSR 未吸收） | B | 中国 DR 诊疗指南(2024) |

---

**报告医师**：________　**审核医师**：________
```

---

## 六、命令行接口

```bash
# 自动模式
python main.py \
  --od /path/to/od_image.jpg \
  --os /path/to/os_image.jpg \
  --detection /path/to/detection.json \
  --exam-date 2026-01-15 \
  --mode auto \
  --output /path/to/output/

# 半自动确认模式
python main.py \
  --od /path/to/od_image.jpg \
  --os /path/to/os_image.jpg \
  --detection /path/to/detection.json \
  --mode review \
  --output /path/to/output/

# 指定配置
python main.py \
  --od ... --os ... --detection ... \
  --config /path/to/config.yaml \
  --mode auto

# 单眼模式（仅一眼有图像）
python main.py \
  --od /path/to/od_image.jpg \
  --detection /path/to/detection.json \
  --mode auto
```

### 病灶检测 JSON 输入格式

```json
{
  "OD": {
    "hemorrhage_count": 15,
    "microaneurysm_count": 23,
    "hard_exudate_count": 8,
    "cotton_wool_spot_count": 1,
    "neovascularization_present": false,
    "drusen_count": 0,
    "pigment_epithelial_detachment": false,
    "subretinal_fluid": false,
    "vitreous_hemorrhage": false,
    "retinal_tear": false,
    "retinal_detachment": false
  },
  "OS": {
    "hemorrhage_count": 2,
    "microaneurysm_count": 1,
    "hard_exudate_count": 0,
    "cotton_wool_spot_count": 0,
    "neovascularization_present": false,
    "drusen_count": 0,
    "pigment_epithelial_detachment": false,
    "subretinal_fluid": false,
    "vitreous_hemorrhage": false,
    "retinal_tear": false,
    "retinal_detachment": false
  }
}
```

---

## 七、项目结构

```
Report_generation/
├── main.py                       # CLI 入口
├── config.yaml                   # 全局配置
├── requirements.txt              # Python 依赖
│
├── src/
│   ├── __init__.py
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py              # ReportState 定义
│   │   └── workflow.py           # LangGraph StateGraph 构建 + 条件路由
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── image_analyzer.py     # 多模态图像分析 Agent
│   │   ├── lesion_comparator.py  # 病灶对比 + 分歧标注 Agent
│   │   ├── risk_assessor.py      # Tool-Calling 风险评估 Agent
│   │   ├── report_generator.py   # 报告组装 Agent
│   │   └── review_gate.py        # 半自动模式确认节点
│   ├── vision/
│   │   ├── __init__.py
│   │   └── provider.py           # VisionModelProvider 工厂 + Cloud/Local 实现
│   ├── knowledge/
│   │   ├── __init__.py
│   │   ├── loader.py             # 知识库 YAML 加载器
│   │   └── tools.py              # Tool-Calling 工具定义
│   ├── report/
│   │   ├── __init__.py
│   │   ├── template.py           # Markdown 报告模板
│   │   └── pdf_renderer.py       # Markdown → PDF 渲染
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # config.yaml 加载
│       └── image_utils.py        # 图像编码/处理工具
│
├── knowledge/                    # 眼科知识库
│   ├── diseases/
│   │   ├── diabetic_retinopathy.yaml
│   │   ├── amd.yaml
│   │   ├── rvo.yaml
│   │   └── ...
│   ├── normal.yaml
│   └── uncertainty_rules.yaml
│
└── tests/
    ├── test_image_analyzer.py
    ├── test_lesion_comparator.py
    ├── test_risk_assessor.py
    ├── test_report_generator.py
    └── test_workflow.py
```

---

## 八、关键依赖

```
langchain
langgraph
langchain-deepseek      # DeepSeek 模型
langchain-openai         # OpenAI / 本地兼容 API
langchain-community      # PubMed 检索等社区工具
pyyaml                   # 知识库解析
weasyprint               # Markdown → PDF 渲染
markdown                 # Markdown 处理
pillow                   # 图像处理
rich                     # 终端美化和进度显示
click                    # CLI 参数解析
biopython                # PubMed Entrez API
```

---

## 九、测试策略

| 层级 | 内容 | 工具 |
|------|------|------|
| 单元测试 | 各 Agent 独立逻辑（mock 模型调用） | pytest |
| 集成测试 | StateGraph 完整流水线（mock 外部 API） | pytest |
| 知识库验证 | YAML schema 校验，规则一致性检查 | pytest + jsonschema |
| 报告格式验证 | Markdown 结构检查，PDF 生成验证 | pytest |

---

## 十、限制与边界

1. **图像数量**：超广角眼底图像，双眼各 1 张（可扩展到多模态图像如 FFA/OCT）
2. **模型定性限制**：多模态模型仅输出定性描述，不要求定量；数量对比仅基于检测 JSON
3. **知识库维护**：疾病知识库需由眼科专业人员持续更新，系统提供 YAML Schema 校验
4. **PDF 中的图像**：超广角图像直接嵌入 PDF，标注图需由上游系统提供或省略（目前的方案先暂定不展示标注图）
5. **离线模式**：文献检索工具（PubMed）需网络连接；本地知识库可离线使用
6. **语言**：仅支持中文报告输出
