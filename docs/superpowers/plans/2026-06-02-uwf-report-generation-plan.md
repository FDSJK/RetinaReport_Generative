# 超广角眼底检查报告生成系统 — 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 基于 LangGraph 多 Agent 流水线，输入双眼 UWF 图像+病灶检测 JSON，自动生成专业眼科临床报告（Markdown + PDF）。

**Architecture:** LangGraph StateGraph 串联 6 个节点（image_analyzer → lesion_comparator → risk_assessor → report_generator → review_gate → pdf_renderer），risk_assessor 为 Tool-Calling Agent，本地 YAML 知识库 + 外部工具检索。

**Tech Stack:** LangGraph, LangChain, DeepSeek/OpenAI 兼容多模态模型, WeasyPrint, PyYAML, Click, Rich, Pytest

---

### Task 1: 项目脚手架与依赖配置

**Files:**
- Create: `requirements.txt`
- Create: `config.yaml`
- Create: `src/__init__.py`
- Create: `src/graph/__init__.py`
- Create: `src/agents/__init__.py`
- Create: `src/vision/__init__.py`
- Create: `src/knowledge/__init__.py`
- Create: `src/report/__init__.py`
- Create: `src/utils/__init__.py`
- Create: `knowledge/diseases/.gitkeep`
- Create: `tests/__init__.py`

- [ ] **Step 1: 创建目录结构和文件**

```bash
mkdir -p src/graph src/agents src/vision src/knowledge src/report src/utils
mkdir -p knowledge/diseases tests
touch src/__init__.py src/graph/__init__.py src/agents/__init__.py
touch src/vision/__init__.py src/knowledge/__init__.py src/report/__init__.py
touch src/utils/__init__.py tests/__init__.py knowledge/diseases/.gitkeep
```

- [ ] **Step 2: 写入 requirements.txt**

```txt
langchain>=0.3.0
langgraph>=0.2.0
langchain-deepseek>=0.1.0
langchain-openai>=0.2.0
langchain-community>=0.3.0
pyyaml>=6.0
weasyprint>=62.0
markdown>=3.7
pillow>=10.0
click>=8.1
rich>=13.0
pytest>=8.0
```

- [ ] **Step 3: 写入 config.yaml**

```yaml
vision:
  provider: cloud
  cloud:
    model: deepseek-chat
    model_provider: deepseek
    temperature: 0.3
  local:
    model: qwen2-vl-7b
    base_url: http://localhost:11434/v1
    api_key: ollama
    temperature: 0.3

report:
  auto_mode: true
  check_date: null

pdf:
  page_size: A4
  font_family: SimSun
```

- [ ] **Step 4: 安装依赖并验证**

```bash
pip install -r requirements.txt
python -c "import langgraph; import langchain; print('OK')"
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "chore: scaffold project structure and dependencies"
```

---

### Task 2: 配置加载器与图像工具

**Files:**
- Create: `src/utils/config.py`
- Create: `src/utils/image_utils.py`
- Create: `tests/test_config.py`
- Create: `tests/test_image_utils.py`

- [ ] **Step 1: 写测试 test_config.py**

```python
import os
import pytest
import tempfile
from src.utils.config import load_config


def test_load_config_returns_dict():
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write("vision:\n  provider: cloud\n")
        path = f.name
    try:
        config = load_config(path)
        assert isinstance(config, dict)
        assert config["vision"]["provider"] == "cloud"
    finally:
        os.unlink(path)


def test_load_config_default_path_exists():
    import os
    config = load_config()
    assert "vision" in config
    assert "report" in config
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_config.py -v
```
Expected: FAIL (module not found)

- [ ] **Step 3: 实现 config.py**

```python
import os
import yaml


def load_config(config_path: str | None = None) -> dict:
    if config_path is None:
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "config.yaml"
        )
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_config.py -v
```

- [ ] **Step 5: 写测试 test_image_utils.py**

```python
import os
import tempfile
from PIL import Image
from src.utils.image_utils import encode_image_base64, load_image


def test_load_image_returns_pil_image():
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        img = Image.new('RGB', (100, 100), color='red')
        img.save(f.name)
        path = f.name
    try:
        result = load_image(path)
        assert isinstance(result, Image.Image)
        assert result.size == (100, 100)
    finally:
        os.unlink(path)


def test_encode_image_base64_returns_string():
    with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
        img = Image.new('RGB', (10, 10), color='blue')
        img.save(f.name)
        path = f.name
    try:
        result = encode_image_base64(path)
        assert isinstance(result, str)
        assert len(result) > 0
    finally:
        os.unlink(path)
```

- [ ] **Step 6: 运行测试确认失败**

```bash
python -m pytest tests/test_image_utils.py -v
```
Expected: FAIL

- [ ] **Step 7: 实现 image_utils.py**

```python
import base64
import io
from PIL import Image


def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def encode_image_base64(path: str) -> str:
    img = load_image(path)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
```

- [ ] **Step 8: 运行测试确认通过**

```bash
python -m pytest tests/test_image_utils.py -v
```

- [ ] **Step 9: Commit**

```bash
git add -A && git commit -m "feat: add config loader and image utilities"
```

---

### Task 3: ReportState 定义

**Files:**
- Create: `src/graph/state.py`

- [ ] **Step 1: 实现 state.py**

```python
from typing import TypedDict, Optional


class EyeFindings(TypedDict):
    description: str


class LesionComparison(TypedDict, total=False):
    findings: dict
    divergences: list[dict]


class DiseaseRisk(TypedDict):
    disease: str
    eye: str
    severity: str
    imaging_evidence: list[str]
    risk_factors: list[str]
    differential: list[str]


class Recommendation(TypedDict):
    content: str
    level: str
    source: str


class RiskAssessment(TypedDict):
    diseases: list[DiseaseRisk]
    recommendations: list[Recommendation]


class ReportState(TypedDict):
    image_paths: dict
    detection_data: dict
    mode: str
    check_date: Optional[str]

    image_findings: dict
    lesion_comparison: dict
    risk_assessment: RiskAssessment

    report_markdown: str
    report_pdf_path: str
```

- [ ] **Step 2: 验证类型可导入**

```bash
python -c "from src.graph.state import ReportState; print('OK')"
```

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "feat: define ReportState TypedDict"
```

---

### Task 4: 多模态模型抽象层

**Files:**
- Create: `src/vision/provider.py`
- Create: `tests/test_vision_provider.py`

- [ ] **Step 1: 写测试 test_vision_provider.py**

```python
import pytest
from unittest.mock import patch, MagicMock
from src.vision.provider import create_vision_provider, CloudVisionProvider, LocalVisionProvider


def test_create_vision_provider_cloud():
    config = {
        "vision": {
            "provider": "cloud",
            "cloud": {"model": "deepseek-chat", "model_provider": "deepseek"},
            "local": {"model": "qwen2-vl-7b", "base_url": "http://localhost:11434/v1", "api_key": "ollama"}
        }
    }
    provider = create_vision_provider(config)
    assert isinstance(provider, CloudVisionProvider)


def test_create_vision_provider_local():
    config = {
        "vision": {
            "provider": "local",
            "cloud": {"model": "deepseek-chat", "model_provider": "deepseek"},
            "local": {"model": "qwen2-vl-7b", "base_url": "http://localhost:11434/v1", "api_key": "ollama"}
        }
    }
    provider = create_vision_provider(config)
    assert isinstance(provider, LocalVisionProvider)


@patch("src.vision.provider.init_chat_model")
def test_cloud_provider_analyze_returns_string(mock_init):
    mock_model = MagicMock()
    mock_model.invoke.return_value = MagicMock(content="右眼后极部可见散在出血点")
    mock_init.return_value = mock_model

    provider = CloudVisionProvider(
        model="deepseek-chat",
        model_provider="deepseek",
        temperature=0.3
    )
    result = provider.analyze(["/fake/path.jpg"], "描述图像")
    assert isinstance(result, str)
    assert "出血" in result
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_vision_provider.py -v
```

- [ ] **Step 3: 实现 provider.py**

```python
from typing import Protocol
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage
from src.utils.image_utils import encode_image_base64


class VisionModelProvider(Protocol):
    def analyze(self, image_paths: list[str], prompt: str) -> str: ...


class CloudVisionProvider:
    def __init__(self, model: str, model_provider: str, temperature: float = 0.3):
        self._model = init_chat_model(model, model_provider=model_provider)
        self._model.temperature = temperature

    def analyze(self, image_paths: list[str], prompt: str) -> str:
        content_blocks = [{"type": "text", "text": prompt}]
        for path in image_paths:
            b64 = encode_image_base64(path)
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        message = HumanMessage(content=content_blocks)
        response = self._model.invoke([message])
        return response.content


class LocalVisionProvider:
    def __init__(self, model: str, base_url: str, api_key: str, temperature: float = 0.3):
        self._model = init_chat_model(
            model,
            model_provider="openai",
            base_url=base_url,
            api_key=api_key,
        )
        self._model.temperature = temperature

    def analyze(self, image_paths: list[str], prompt: str) -> str:
        content_blocks = [{"type": "text", "text": prompt}]
        for path in image_paths:
            b64 = encode_image_base64(path)
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        message = HumanMessage(content=content_blocks)
        response = self._model.invoke([message])
        return response.content


def create_vision_provider(config: dict) -> VisionModelProvider:
    vision_cfg = config["vision"]
    provider_type = vision_cfg["provider"]
    if provider_type == "cloud":
        cloud = vision_cfg["cloud"]
        return CloudVisionProvider(
            model=cloud["model"],
            model_provider=cloud["model_provider"],
            temperature=cloud.get("temperature", 0.3)
        )
    elif provider_type == "local":
        local = vision_cfg["local"]
        return LocalVisionProvider(
            model=local["model"],
            base_url=local["base_url"],
            api_key=local["api_key"],
            temperature=local.get("temperature", 0.3)
        )
    else:
        raise ValueError(f"Unknown vision provider type: {provider_type}")
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_vision_provider.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: add vision model provider with cloud/local support"
```

---

### Task 5: 知识库加载器

**Files:**
- Create: `src/knowledge/loader.py`
- Create: `tests/test_knowledge_loader.py`

- [ ] **Step 1: 写测试 test_knowledge_loader.py**

```python
import os
import tempfile
from src.knowledge.loader import KnowledgeLoader, DiseaseEntry


def test_load_diseases_returns_list():
    with tempfile.TemporaryDirectory() as tmpdir:
        disease_dir = os.path.join(tmpdir, "diseases")
        os.makedirs(disease_dir)
        yaml_content = """
disease: 测试疾病
disease_en: Test Disease
category: 测试类别
risk_factors: []
imaging_findings: []
lesion_triggers: {}
differential: []
severity_grading: {}
recommendations: []
"""
        with open(os.path.join(disease_dir, "test.yaml"), "w") as f:
            f.write(yaml_content)

        loader = KnowledgeLoader(tmpdir)
        diseases = loader.load_diseases()
        assert len(diseases) >= 1
        assert diseases[0].disease == "测试疾病"


def test_load_uncertainty_rules_returns_dict():
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_content = """
model_positive_detection_negative:
  description: "test"
  terminology: "可疑"
detection_positive_model_negative:
  description: "test"
  terminology: "请结合临床"
"""
        with open(os.path.join(tmpdir, "uncertainty_rules.yaml"), "w") as f:
            f.write(yaml_content)

        loader = KnowledgeLoader(tmpdir)
        rules = loader.load_uncertainty_rules()
        assert "model_positive_detection_negative" in rules
        assert rules["model_positive_detection_negative"]["terminology"] == "可疑"


def test_search_diseases_by_triggers():
    with tempfile.TemporaryDirectory() as tmpdir:
        disease_dir = os.path.join(tmpdir, "diseases")
        os.makedirs(disease_dir)
        yaml_content = """
disease: 测试疾病
disease_en: Test
category: 测试
risk_factors: []
imaging_findings: [出血]
lesion_triggers:
  hemorrhage_count:
    threshold: 5
    description: test
differential: []
severity_grading: {}
recommendations: []
"""
        with open(os.path.join(disease_dir, "test.yaml"), "w") as f:
            f.write(yaml_content)

        loader = KnowledgeLoader(tmpdir)
        matches = loader.search_diseases({"hemorrhage_count": 10})
        assert len(matches) >= 1
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_knowledge_loader.py -v
```

- [ ] **Step 3: 实现 loader.py**

```python
import os
import yaml
from dataclasses import dataclass, field


@dataclass
class DiseaseEntry:
    disease: str
    disease_en: str
    category: str
    risk_factors: list[str] = field(default_factory=list)
    imaging_findings: list[str] = field(default_factory=list)
    lesion_triggers: dict = field(default_factory=dict)
    differential: list[str] = field(default_factory=list)
    severity_grading: dict = field(default_factory=dict)
    recommendations: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "DiseaseEntry":
        return cls(
            disease=data["disease"],
            disease_en=data.get("disease_en", ""),
            category=data.get("category", ""),
            risk_factors=data.get("risk_factors", []),
            imaging_findings=data.get("imaging_findings", []),
            lesion_triggers=data.get("lesion_triggers", {}),
            differential=data.get("differential", []),
            severity_grading=data.get("severity_grading", {}),
            recommendations=data.get("recommendations", []),
        )


class KnowledgeLoader:
    def __init__(self, knowledge_dir: str | None = None):
        if knowledge_dir is None:
            knowledge_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "knowledge"
            )
        self._dir = knowledge_dir
        self._diseases_cache: list[DiseaseEntry] | None = None
        self._rules_cache: dict | None = None

    def load_diseases(self) -> list[DiseaseEntry]:
        if self._diseases_cache is not None:
            return self._diseases_cache
        diseases = []
        disease_dir = os.path.join(self._dir, "diseases")
        if os.path.isdir(disease_dir):
            for fname in sorted(os.listdir(disease_dir)):
                if fname.endswith((".yaml", ".yml")):
                    with open(os.path.join(disease_dir, fname), "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                        if data:
                            diseases.append(DiseaseEntry.from_dict(data))
        self._diseases_cache = diseases
        return diseases

    def load_uncertainty_rules(self) -> dict:
        if self._rules_cache is not None:
            return self._rules_cache
        path = os.path.join(self._dir, "uncertainty_rules.yaml")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                self._rules_cache = yaml.safe_load(f) or {}
        else:
            self._rules_cache = {}
        return self._rules_cache

    def search_diseases(self, detection_data: dict) -> list[DiseaseEntry]:
        diseases = self.load_diseases()
        matched = []
        for disease in diseases:
            for trigger_key, trigger_def in disease.lesion_triggers.items():
                if trigger_key in detection_data:
                    value = detection_data[trigger_key]
                    if isinstance(value, bool):
                        if value:
                            matched.append(disease)
                            break
                    elif isinstance(value, (int, float)):
                        threshold = trigger_def.get("threshold", 0)
                        if value >= threshold:
                            matched.append(disease)
                            break
        return matched
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_knowledge_loader.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: add knowledge loader with disease search and uncertainty rules"
```

---

### Task 6: 初始知识库 YAML

**Files:**
- Create: `knowledge/normal.yaml`
- Create: `knowledge/uncertainty_rules.yaml`
- Create: `knowledge/diseases/diabetic_retinopathy.yaml`
- Create: `knowledge/diseases/amd.yaml`
- Create: `knowledge/diseases/rvo.yaml`
- Create: `knowledge/diseases/rao.yaml`
- Create: `knowledge/diseases/pathologic_myopia.yaml`
- Create: `knowledge/diseases/retinal_detachment.yaml`
- Create: `knowledge/diseases/glaucoma.yaml`
- Create: `knowledge/diseases/csr.yaml`

- [ ] **Step 1: 写入 knowledge/normal.yaml**

```yaml
disease: 正常眼底
disease_en: Normal Fundus
category: 正常
risk_factors: []
imaging_findings:
  - 视盘边界清晰，色泽正常，C/D ≤ 0.3
  - 视网膜血管走行正常，A:V ≈ 2:3
  - 黄斑中心凹反光可见
  - 视网膜无出血、渗出、水肿
  - 周边部未见明显变性区
lesion_triggers: {}
differential: []
severity_grading: {}
recommendations:
  - recommendation: 建议定期眼科体检（每年1次）
    level: B
    source: 临床常规
```

- [ ] **Step 2: 写入 knowledge/uncertainty_rules.yaml**

```yaml
model_positive_detection_negative:
  description: "影像分析提示{lesion}样改变，检测未见明显定量异常"
  terminology: "可疑"
  suggestion: "建议随访观察或进一步检查确认"

detection_positive_model_negative:
  description: "检测提示{count}处{lesion}，影像分析未见明显对应改变"
  terminology: "请结合临床"
  suggestion: "建议结合临床判断"

qualitative_only:
  agreed: "无分歧"
  conflict: "影像分析提示{model_finding}，检测未见明显{lesion}——可疑"
```

- [ ] **Step 3: 写入 knowledge/diseases/diabetic_retinopathy.yaml**

```yaml
disease: 糖尿病视网膜病变
disease_en: Diabetic Retinopathy
category: 血管性疾病
risk_factors: ["糖尿病史", "高血压", "高血脂"]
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
    description: "≥5处出血灶提示至少中度NPDR"
  microaneurysm_count:
    threshold: 5
    description: "≥5处微动脉瘤提示DR可能"
  hard_exudate_count:
    threshold: 5
    description: "≥5处硬性渗出提示DR可能"
  cotton_wool_spot_count:
    threshold: 2
    description: "≥2处棉绒斑提示DR可能"
  neovascularization_present:
    description: "新生血管存在提示PDR"
  vitreous_hemorrhage:
    description: "玻璃体积血提示PDR"
differential:
  - 视网膜静脉阻塞
  - 高血压视网膜病变
  - 放射性视网膜病变
severity_grading:
  无明显DR: 未见明显DR相关改变
  轻度NPDR: 仅有微动脉瘤
  中度NPDR: "介于轻度和重度之间（微动脉瘤+出血+渗出，未达4-2-1标准）"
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

- [ ] **Step 4: 写入 knowledge/diseases/amd.yaml**

```yaml
disease: 年龄相关性黄斑变性
disease_en: Age-related Macular Degeneration
category: 黄斑疾病
risk_factors: ["年龄>50岁", "吸烟", "家族史", "高血压"]
imaging_findings:
  - 玻璃膜疣
  - 视网膜色素上皮异常（色素增生/萎缩）
  - 地图样萎缩
  - 脉络膜新生血管（CNV）
  - 视网膜下/视网膜内积液
  - 视网膜下出血
  - 盘状瘢痕
lesion_triggers:
  drusen_count:
    threshold: 5
    description: "≥5处玻璃膜疣提示AMD可能"
  pigment_epithelial_detachment:
    description: "PED存在提示AMD可能"
  subretinal_fluid:
    description: "视网膜下积液提示湿性AMD或CNV"
  hemorrhage_count:
    threshold: 1
    description: "存在出血需警惕湿性AMD"
differential:
  - 病理性近视性黄斑变性
  - 中心性浆液性脉络膜视网膜病变
  - 息肉状脉络膜血管病变（PCV）
severity_grading:
  早期AMD: 中等大小玻璃膜疣（≥63μm），无色素异常
  中期AMD: 大玻璃膜疣（≥125μm）和/或RPE异常
  晚期干性AMD: 地图样萎缩
  晚期湿性AMD: CNV / 视网膜下积液/出血 / 盘状瘢痕
recommendations:
  - recommendation: 建议行OCT检查明确黄斑区结构改变
    level: A
    source: AREDS / 中国AMD诊疗指南
  - recommendation: 若怀疑CNV，建议行OCTA或FFA+ICGA检查
    level: A
    source: 中国AMD诊疗指南
  - recommendation: 若确诊湿性AMD，建议抗VEGF治疗（雷珠单抗/阿柏西普/康柏西普）
    level: A
    source: CATT / VIEW / 中国AMD诊疗指南
  - recommendation: 建议补充AREDS2配方营养补充剂（干性AMD）
    level: B
    source: AREDS2
  - recommendation: 建议使用Amsler表自测，眼科定期随访
    level: B
    source: 临床常规
```

- [ ] **Step 5: 写入 knowledge/diseases/rvo.yaml**

```yaml
disease: 视网膜静脉阻塞
disease_en: Retinal Vein Occlusion
category: 血管性疾病
risk_factors: ["高血压", "糖尿病", "高血脂", "青光眼", "高同型半胱氨酸血症"]
imaging_findings:
  - 视网膜出血（火焰状/片状，沿静脉分布）
  - 棉绒斑
  - 视网膜静脉迂曲扩张
  - 视盘水肿
  - 黄斑水肿
  - 侧支循环形成
  - 无灌注区（FFA可见）
lesion_triggers:
  hemorrhage_count:
    threshold: 10
    description: "≥10处出血灶需警惕RVO"
  cotton_wool_spot_count:
    threshold: 2
    description: "≥2处棉绒斑需警惕RVO"
differential:
  - 糖尿病视网膜病变
  - 高血压视网膜病变
  - 眼部缺血综合征
severity_grading:
  CRVO非缺血型: 静脉迂曲扩张，散在出血，无显著无灌注区
  CRVO缺血型: 大量出血+棉绒斑，FFA示大面积无灌注区。虹膜新生血管风险>45%
  BRVO: 沿阻塞静脉分布区的出血/渗出/水肿
recommendations:
  - recommendation: 建议行OCT检查明确黄斑水肿程度
    level: A
    source: SCORE2 / 中国RVO诊疗共识
  - recommendation: 建议行FFA检查明确无灌注区范围
    level: A
    source: 中国RVO诊疗共识
  - recommendation: 若OCT确认黄斑水肿，建议抗VEGF治疗（雷珠单抗/阿柏西普）
    level: A
    source: SCORE2 / LEAVO
  - recommendation: 若存在大面积无灌注区或虹膜新生血管，建议行PRP
    level: A
    source: CVOS
  - recommendation: 建议内科排查高血压/糖尿病/高血脂等全身危险因素
    level: A
    source: 临床常规
```

- [ ] **Step 6: 写入 knowledge/diseases/rao.yaml**

```yaml
disease: 视网膜动脉阻塞
disease_en: Retinal Artery Occlusion
category: 血管性疾病
risk_factors: ["高血压", "糖尿病", "高血脂", "心房颤动", "颈动脉狭窄", "心脏瓣膜病"]
imaging_findings:
  - 视网膜动脉变细
  - 视网膜后极部灰白色水肿（樱桃红斑）
  - 视网膜动脉内栓子可见
  - 睫状视网膜动脉（部分保留）
lesion_triggers: {}
differential:
  - 眼动脉阻塞
  - 前部缺血性视神经病变
severity_grading:
  CRAO: "视网膜中央动脉阻塞——后极部视网膜灰白色水肿，黄斑樱桃红斑"
  BRAO: 视网膜分支动脉阻塞——沿阻塞分支分布区的视网膜水肿
  Ophthalmic_Artery_Occlusion: 眼动脉阻塞——无樱桃红斑的视网膜水肿+脉络膜无灌注
recommendations:
  - recommendation: 眼科急诊处理——立即降眼压（前房穿刺/碳酸酐酶抑制剂）、眼球按摩
    level: A
    source: 中国RAO诊疗专家共识
  - recommendation: 建议紧急神经内科/心内科会诊，排查栓塞来源（颈动脉超声、心脏超声、Holter）
    level: A
    source: AHA/ASA指南
  - recommendation: CRAO发病<4.5h，若无禁忌证可考虑静脉溶栓（争议中，需神经内科评估）
    level: B
    source: AHA/ASA指南
```

- [ ] **Step 7: 写入 knowledge/diseases/pathologic_myopia.yaml**

```yaml
disease: 病理性近视
disease_en: Pathologic Myopia
category: 退行性疾病
risk_factors: ["高度近视（屈光度≤-6.0D或眼轴≥26.5mm）", "家族史"]
imaging_findings:
  - 豹纹状眼底
  - 视盘旁萎缩弧（α区/β区）
  - 后巩膜葡萄肿
  - 漆裂纹
  - Fuchs斑
  - 脉络膜视网膜萎缩
  - 近视性黄斑劈裂
  - 近视性CNV
lesion_triggers:
  hemorrhage_count:
    threshold: 1
    description: "存在出血需警惕近视性CNV或漆裂纹"
subretinal_fluid:
    description: "视网膜下积液需警惕近视性CNV"
differential:
  - 年龄相关性黄斑变性
  - 血管样条纹
severity_grading:
  META-PM_Category2: 弥漫性脉络膜视网膜萎缩
  META-PM_Category3: 斑片状脉络膜视网膜萎缩
  META-PM_Category4: 黄斑萎缩（累及中心凹）
  plus_lesions: "漆裂纹 / CNV / Fuchs斑（附加病变）"
recommendations:
  - recommendation: 建议行OCT检查明确黄斑区结构（有无劈裂/CNV/萎缩）
    level: A
    source: META-PM / 中国病理性近视诊疗共识
  - recommendation: 若怀疑CNV，建议行OCTA检查
    level: A
    source: 中国病理性近视诊疗共识
  - recommendation: 若确诊近视性CNV，建议抗VEGF治疗
    level: A
    source: MYRROR / RADIANCE
  - recommendation: 建议定期眼底检查（6-12月），监测萎缩进展
    level: B
    source: 临床常规
```

- [ ] **Step 8: 写入 knowledge/diseases/retinal_detachment.yaml**

```yaml
disease: 视网膜脱离
disease_en: Retinal Detachment
category: 视网膜疾病
risk_factors: ["高度近视", "外伤史", "眼部手术史", "视网膜脱离家族史", "视网膜格子样变性"]
imaging_findings:
  - 视网膜隆起，呈灰白色波浪状
  - 视网膜裂孔（马蹄孔/圆孔/锯齿缘离断）
  - 视网膜下积液
  - 玻璃体色素颗粒（烟尘征，提示裂孔存在）
  - 增殖性玻璃体视网膜病变
lesion_triggers:
  retinal_tear:
    description: "视网膜裂孔存在，需紧急处理"
  retinal_detachment:
    description: "视网膜脱离存在，需紧急处理"
differential:
  - 渗出性视网膜脱离
  - 牵拉性视网膜脱离（DR/PDR相关）
  - 视网膜劈裂
severity_grading:
  孔源性RD_黄斑在位: 裂孔存在，脱离未累及黄斑（急诊手术）
  孔源性RD_黄斑脱离: 脱离已累及黄斑（限期手术）
  牵拉性RD: PDR等引起，玻璃体视网膜牵拉所致
  渗出性RD: 葡萄膜炎/肿瘤等引起，无裂孔
recommendations:
  - recommendation: "孔源性RD：急诊手术（巩膜扣带术/玻璃体切除术）——黄斑在位者应24h内手术"
    level: A
    source: 中国视网膜脱离诊疗指南
  - recommendation: 若为牵拉性RD（PDR相关），建议玻璃体切除术
    level: A
    source: 中国DR诊疗指南(2024)
  - recommendation: 若为渗出性RD，需查找原发病（葡萄膜炎/肿瘤等）
    level: A
    source: 临床常规
```

- [ ] **Step 9: 写入 knowledge/diseases/glaucoma.yaml**

```yaml
disease: 青光眼性视神经病变
disease_en: Glaucomatous Optic Neuropathy
category: 视神经疾病
risk_factors: ["高眼压", "年龄>40岁", "青光眼家族史", "高度近视", "糖尿病"]
imaging_findings:
  - 视盘杯盘比增大（C/D > 0.5）
  - 盘沿变窄/切迹
  - 视盘周围萎缩弧
  - 视网膜神经纤维层缺损（RNFLD）
  - 视盘线状出血（Drance出血）
  - 视网膜神经纤维层楔形缺损
lesion_triggers: {}
differential:
  - 生理性大视杯
  - 前部缺血性视神经病变
  - 压迫性视神经病变
severity_grading:
  早期: C/D 0.5-0.7，局限RNFLD
  中期: C/D 0.7-0.85，弥漫RNFLD
  晚期: C/D > 0.85，广泛RNFLD+视野缺损
recommendations:
  - recommendation: 建议测量眼压（Goldmann压平眼压计）
    level: A
    source: 中国青光眼诊疗指南
  - recommendation: 建议行视盘OCT（RNFL厚度+GCC分析）
    level: A
    source: 中国青光眼诊疗指南
  - recommendation: 建议行视野检查（Humphrey 24-2或30-2）
    level: A
    source: 中国青光眼诊疗指南
  - recommendation: 若眼压升高，建议降眼压治疗（药物/激光/手术）
    level: A
    source: OHTS / EMGT
  - recommendation: 建议长期随访（每3-12月，依分期而定）
    level: A
    source: 中国青光眼诊疗指南
```

- [ ] **Step 10: 写入 knowledge/diseases/csr.yaml**

```yaml
disease: 中心性浆液性脉络膜视网膜病变
disease_en: Central Serous Chorioretinopathy
category: 黄斑疾病
risk_factors: ["精神压力", "A型性格", "糖皮质激素使用史", "妊娠", "库欣综合征"]
imaging_findings:
  - 黄斑区局限性浆液性视网膜脱离
  - RPE渗漏点（FFA可见炊烟状/墨渍状渗漏）
  - 浆液性PED
lesion_triggers:
  subretinal_fluid:
    description: "视网膜下积液需警惕CSR"
  pigment_epithelial_detachment:
    description: "PED存在需警惕慢性CSR"
differential:
  - 湿性AMD（CNV）
  - 息肉状脉络膜血管病变（PCV）
  - 葡萄膜炎继发渗出性脱离
severity_grading:
  急性CSR: 起病<3月，黄斑区浆液性脱离，RPE渗漏点
  慢性CSR: 持续>3月，RPE弥漫失代偿，下方重力区RPE萎缩带
recommendations:
  - recommendation: 建议行OCT检查确认浆液性脱离范围及视网膜下液量
    level: A
    source: 中国CSC诊疗专家共识
  - recommendation: 建议行FFA+ICGA明确渗漏点和脉络膜高通透性状态
    level: B
    source: 中国CSC诊疗专家共识
  - recommendation: "急性CSR：建议观察3月，多数可自行吸收；避免糖皮质激素"
    level: A
    source: 中国CSC诊疗专家共识
  - recommendation: 慢性CSR或视力需求高者：考虑阈值下微脉冲激光或半量PDT
    level: B
    source: PLACE / 中国CSC诊疗专家共识
  - recommendation: 若怀疑继发CNV（OCTA可见CNV网络），行抗VEGF治疗
    level: B
    source: 临床常规
```

- [ ] **Step 11: 验证知识库可加载**

```bash
python -c "
from src.knowledge.loader import KnowledgeLoader
loader = KnowledgeLoader()
diseases = loader.load_diseases()
print(f'Loaded {len(diseases)} diseases:')
for d in diseases:
    print(f'  - {d.disease} ({d.disease_en})')
rules = loader.load_uncertainty_rules()
print(f'Rules keys: {list(rules.keys())}')
"
```
Expected: 列出 8 种疾病 + normal + uncertainty rules

- [ ] **Step 12: Commit**

```bash
git add -A && git commit -m "feat: add initial ophthalmology knowledge base (8 diseases)"
```

---

### Task 7: 知识库检索工具

**Files:**
- Create: `src/knowledge/tools.py`
- Create: `tests/test_knowledge_tools.py`

- [ ] **Step 1: 写测试 test_knowledge_tools.py**

```python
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
    assert "search_local_kb" in tool_names
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_knowledge_tools.py -v
```

- [ ] **Step 3: 实现 tools.py**

```python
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
    return [
        search_local_kb_tool(loader),
        search_literature_tool(),
        search_guidelines_tool(),
    ]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_knowledge_tools.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: add knowledge search tools (local KB + literature/guidelines stubs)"
```

---

### Task 8: Image Analyzer Agent

**Files:**
- Create: `src/agents/image_analyzer.py`
- Create: `tests/test_image_analyzer.py`

- [ ] **Step 1: 写测试 test_image_analyzer.py**

```python
from unittest.mock import patch, MagicMock
from src.agents.image_analyzer import image_analyzer_node


def test_image_analyzer_returns_qualitative_descriptions():
    mock_provider = MagicMock()
    mock_provider.analyze.return_value = """OD（右眼）：后极部散在点片状出血，颞侧可见硬性渗出。
OS（左眼）：黄斑区局限性浆液性脱离样改变。"""

    state = {
        "image_paths": {"OD": "/fake/od.jpg", "OS": "/fake/os.jpg"},
        "detection_data": {
            "OD": {"hemorrhage_count": 15},
            "OS": {"hemorrhage_count": 2}
        }
    }

    result = image_analyzer_node(state, mock_provider)
    assert "image_findings" in result
    findings = result["image_findings"]
    assert "OD" in findings
    assert "OS" in findings
    assert isinstance(findings["OD"], str)
    assert len(findings["OD"]) > 0
    mock_provider.analyze.assert_called_once()


def test_image_analyzer_single_eye():
    mock_provider = MagicMock()
    mock_provider.analyze.return_value = "OD（右眼）：后极部可见散在出血灶。"
    state = {"image_paths": {"OD": "/fake/od.jpg"}, "detection_data": {}}
    result = image_analyzer_node(state, mock_provider)
    assert "OD" in result["image_findings"]
    assert "OS" not in result["image_findings"]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_image_analyzer.py -v
```

- [ ] **Step 3: 实现 image_analyzer.py**

```python
from src.vision.provider import VisionModelProvider


IMAGE_ANALYSIS_PROMPT = """你是一名资深眼科影像诊断医师。请分析以下超广角（UWF）眼底图像，仅作定性描述，不要进行任何定量判断（如计数个数、测量尺寸等）。

请按以下格式输出分析结果：

OD（右眼）：
- 描述后极部、中周部及周边部所见（有无出血、渗出、水肿、新生血管、萎缩、变性等）
- 描述黄斑区状态
- 描述视盘状态
- 描述血管状态

OS（左眼）：
- 同上结构

注意：
1. 仅描述你能看到的，不要推测
2. 使用专业术语（如"散在点片状出血""硬性渗出""局限性浆液性脱离样改变"等）
3. 不要写数量——不要写「15处出血」这类定量描述
4. 若某部位未见明显异常，请写「未见明显异常」
5. 单眼图像时只描述该眼，不编造对侧眼信息"""


def image_analyzer_node(state: dict, vision_provider: VisionModelProvider) -> dict:
    image_paths = state["image_paths"]
    paths = [p for p in image_paths.values() if p]
    eye_order = [k for k, v in image_paths.items() if v]

    response = vision_provider.analyze(paths, IMAGE_ANALYSIS_PROMPT)

    findings = {}
    for eye in eye_order:
        findings[eye] = _extract_eye_section(response, eye)

    return {"image_findings": findings}


def _extract_eye_section(text: str, eye: str) -> str:
    lines = text.split("\n")
    collecting = False
    collected = []
    for line in lines:
        if eye in line and ("：" in line or ":" in line):
            collecting = True
            _, _, rest = line.partition("：" if "：" in line else ":")
            if rest.strip():
                collected.append(rest.strip())
            continue
        if collecting:
            if ("OD" in line or "OS" in line) and ("：" in line or ":" in line):
                break
            stripped = line.strip()
            if stripped:
                collected.append(stripped)
    return "\n".join(collected) if collected else text
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_image_analyzer.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: add image analyzer agent with qualitative-only prompts"
```

---

### Task 9: Lesion Comparator Agent

**Files:**
- Create: `src/agents/lesion_comparator.py`
- Create: `tests/test_lesion_comparator.py`

- [ ] **Step 1: 写测试 test_lesion_comparator.py**

```python
from src.agents.lesion_comparator import lesion_comparator_node


def test_lesion_comparator_no_divergence():
    state = {
        "image_findings": {"OD": "后极部散在点片状出血，颞侧硬性渗出。"},
        "detection_data": {
            "OD": {"hemorrhage_count": 15, "hard_exudate_count": 8}
        }
    }
    result = lesion_comparator_node(state)
    assert "lesion_comparison" in result
    comp = result["lesion_comparison"]
    assert "OD" in comp
    od_result = comp["OD"]
    assert "agreements" in od_result
    assert "divergences" in od_result


def test_lesion_comparator_model_finds_detection_misses():
    state = {
        "image_findings": {"OD": "黄斑区可见渗出样改变。"},
        "detection_data": {"OD": {"hard_exudate_count": 0}}
    }
    result = lesion_comparator_node(state)
    comp = result["lesion_comparison"]["OD"]
    has_model_only = any(
        "检测未见明显定量异常" in d.get("description", "")
        for d in comp["divergences"]
    )
    assert has_model_only


def test_lesion_comparator_detection_has_model_misses():
    state = {
        "image_findings": {"OD": "视盘边界清晰，后极部未见明显出血。"},
        "detection_data": {"OD": {"hemorrhage_count": 10}}
    }
    result = lesion_comparator_node(state)
    comp = result["lesion_comparison"]["OD"]
    has_detection_only = any(
        "影像分析未见明显对应改变" in d.get("description", "")
        for d in comp["divergences"]
    )
    assert has_detection_only
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_lesion_comparator.py -v
```

- [ ] **Step 3: 实现 lesion_comparator.py**

```python
LESION_KEYWORDS = {
    "出血": "出血灶",
    "exudate": "渗出",
    "渗出": "渗出灶",
    "微动脉瘤": "微动脉瘤",
    "棉绒斑": "棉绒斑",
    "新生血管": "新生血管",
    "玻璃膜疣": "玻璃膜疣",
    "drusen": "玻璃膜疣",
    "水肿": "水肿",
    "脱离": "浆液性脱离",
    "萎缩": "萎缩",
    "色素": "色素异常",
}

DETECTION_KEY_MAP = {
    "出血": "hemorrhage_count",
    "微动脉瘤": "microaneurysm_count",
    "渗出": "hard_exudate_count",
    "棉绒斑": "cotton_wool_spot_count",
    "新生血管": "neovascularization_present",
    "玻璃膜疣": "drusen_count",
    "水肿": "macular_edema",
    "脱离": "subretinal_fluid",
    "萎缩": "atrophy",
    "色素": "pigment_change",
}


def lesion_comparator_node(state: dict) -> dict:
    image_findings = state.get("image_findings", {})
    detection_data = state.get("detection_data", {})

    comparison = {}
    for eye, description in image_findings.items():
        eye_detection = detection_data.get(eye, {})
        comparison[eye] = _compare_single_eye(description, eye_detection)

    return {"lesion_comparison": comparison}


def _compare_single_eye(description: str, detection: dict) -> dict:
    description_lower = description.lower()
    agreements = []
    divergences = []

    for keyword, lesion_name in LESION_KEYWORDS.items():
        detected_in_model = keyword in description_lower
        detection_key = DETECTION_KEY_MAP.get(keyword)
        detected_in_data = False
        if detection_key and detection_key in detection:
            val = detection[detection_key]
            if isinstance(val, bool):
                detected_in_data = val
            elif isinstance(val, (int, float)):
                detected_in_data = val > 0

        if detected_in_model and detected_in_data:
            agreements.append({
                "lesion": lesion_name,
                "model_mention": keyword,
                "detection_key": detection_key,
                "status": "一致"
            })
        elif detected_in_model and not detected_in_data:
            divergences.append({
                "type": "model_positive_detection_negative",
                "lesion": lesion_name,
                "description": f"影像分析提示{lesion_name}样改变，检测未见明显定量异常",
                "terminology": "可疑"
            })

    for det_key, det_val in detection.items():
        if isinstance(det_val, bool) and det_val:
            for keyword, lesion_name in LESION_KEYWORDS.items():
                if DETECTION_KEY_MAP.get(keyword) == det_key and keyword not in description_lower:
                    divergences.append({
                        "type": "detection_positive_model_negative",
                        "lesion": lesion_name,
                        "description": f"检测提示存在{lesion_name}，影像分析未见明显对应改变",
                        "terminology": "请结合临床"
                    })
        elif isinstance(det_val, (int, float)) and det_val > 0:
            for keyword, lesion_name in LESION_KEYWORDS.items():
                if DETECTION_KEY_MAP.get(keyword) == det_key and keyword not in description_lower:
                    divergences.append({
                        "type": "detection_positive_model_negative",
                        "lesion": lesion_name,
                        "description": f"检测提示{int(det_val)}处{lesion_name}，影像分析未见明显对应改变",
                        "terminology": "请结合临床"
                    })

    return {"agreements": agreements, "divergences": divergences}
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_lesion_comparator.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: add lesion comparator with qualitative divergence annotation"
```

---

### Task 10: Risk Assessor Agent (Tool-Calling)

**Files:**
- Create: `src/agents/risk_assessor.py`
- Create: `tests/test_risk_assessor.py`

- [ ] **Step 1: 写测试 test_risk_assessor.py**

```python
from unittest.mock import patch, MagicMock
from src.agents.risk_assessor import risk_assessor_node


def test_risk_assessor_returns_assessment():
    mock_model = MagicMock()
    mock_model.bind_tools.return_value = mock_model
    mock_model.invoke.return_value = MagicMock(
        content="""```json
{
  "diseases": [
    {
      "disease": "糖尿病视网膜病变",
      "eye": "OD",
      "severity": "中度NPDR",
      "imaging_evidence": ["后极部散在点片状出血", "硬性渗出"],
      "risk_factors": ["检测出血灶15处，微动脉瘤23个"],
      "differential": ["视网膜静脉阻塞", "高血压视网膜病变"]
    }
  ],
  "recommendations": [
    {"content": "建议行OCT检查评估黄斑水肿", "level": "B", "source": "中国DR诊疗指南(2024)"}
  ]
}
```"""
    )

    mock_loader = MagicMock()
    mock_loader.load_diseases.return_value = []

    state = {
        "image_findings": {"OD": "后极部散在点片状出血，硬性渗出"},
        "lesion_comparison": {
            "OD": {"agreements": [], "divergences": []}
        },
        "detection_data": {
            "OD": {"hemorrhage_count": 15, "microaneurysm_count": 23}
        }
    }

    result = risk_assessor_node(state, mock_model, mock_loader)
    assert "risk_assessment" in result
    assessment = result["risk_assessment"]
    assert "diseases" in assessment
    assert "recommendations" in assessment
    assert len(assessment["diseases"]) >= 1


def test_risk_assessor_handles_normal_fundus():
    mock_model = MagicMock()
    mock_model.bind_tools.return_value = mock_model
    mock_model.invoke.return_value = MagicMock(
        content="""```json
{"diseases": [], "recommendations": []}
```"""
    )

    mock_loader = MagicMock()
    mock_loader.load_diseases.return_value = []

    state = {
        "image_findings": {"OD": "未见明显异常。"},
        "lesion_comparison": {"OD": {"agreements": [], "divergences": []}},
        "detection_data": {"OD": {}}
    }

    result = risk_assessor_node(state, mock_model, mock_loader)
    assert "risk_assessment" in result
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_risk_assessor.py -v
```

- [ ] **Step 3: 实现 risk_assessor.py**

```python
import json
from langchain_core.messages import HumanMessage, SystemMessage
from src.knowledge.loader import KnowledgeLoader
from src.knowledge.tools import create_knowledge_tools


RISK_ASSESSOR_SYSTEM_PROMPT = """你是一名资深眼科临床专家，负责评估患者眼底疾病风险并给出临床建议。

## 核心原则

1. **证据驱动**：每个结论必须有影像依据或检测数据支持
2. **简洁精炼**：结论先行的风格
3. **建议分级**：A（强烈推荐）/ B（推荐）/ C（可考虑）
4. **来源标注**：每条建议标注出处

## 你需要做的事

1. 分析影像所见和病灶检测数据
2. 使用 search_local_kb 工具检索匹配的疾病信息
3. 如需补充证据，使用 search_literature 或 search_guidelines
4. 综合信息评估每种可能疾病的概率和风险
5. 输出结构化 JSON"""

RISK_ASSESSOR_USER_PROMPT_TEMPLATE = """请根据以下信息进行疾病风险评估：

## 影像所见（多模态模型定性分析）

{image_findings}

## 病灶检测数据（定量）

{detection_data}

## 定性分析分歧

{divergences}

## 输出格式

请输出 JSON 格式：

```json
{{
  "diseases": [
    {{
      "disease": "疾病名称",
      "eye": "OD/OS/双眼",
      "severity": "分期/严重程度",
      "imaging_evidence": ["影像依据1", "影像依据2"],
      "risk_factors": ["风险因素1"],
      "differential": ["需鉴别的疾病1", "需鉴别的疾病2"]
    }}
  ],
  "recommendations": [
    {{
      "content": "建议内容（简洁，≤1行）",
      "level": "A/B/C",
      "source": "证据来源（指南名称/研究名称）"
    }}
  ]
}}
```"""


def risk_assessor_node(
    state: dict,
    model,
    loader: KnowledgeLoader | None = None,
) -> dict:
    if loader is None:
        loader = KnowledgeLoader()

    tools = create_knowledge_tools(loader)
    model_with_tools = model.bind_tools(tools)

    image_findings = state.get("image_findings", {})
    detection_data = state.get("detection_data", {})
    lesion_comparison = state.get("lesion_comparison", {})

    findings_text = _format_image_findings(image_findings)
    detection_text = _format_detection_data(detection_data)
    divergences_text = _format_divergences(lesion_comparison)

    user_prompt = RISK_ASSESSOR_USER_PROMPT_TEMPLATE.format(
        image_findings=findings_text,
        detection_data=detection_text,
        divergences=divergences_text,
    )

    messages = [
        SystemMessage(content=RISK_ASSESSOR_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    response = model_with_tools.invoke(messages)
    content = response.content

    assessment = _parse_assessment_json(content)

    return {"risk_assessment": assessment}


def _format_image_findings(findings: dict) -> str:
    lines = []
    for eye, desc in findings.items():
        lines.append(f"**{eye}**：{desc}")
    return "\n".join(lines) if lines else "无"


def _format_detection_data(data: dict) -> str:
    lines = []
    for eye, metrics in data.items():
        lines.append(f"**{eye}**：")
        for key, val in metrics.items():
            lines.append(f"  - {key}: {val}")
    return "\n".join(lines) if lines else "无"


def _format_divergences(comparison: dict) -> str:
    lines = []
    for eye, comp in comparison.items():
        divs = comp.get("divergences", [])
        for d in divs:
            lines.append(f"- **{eye}**：{d.get('description', '')} [{d.get('terminology', '')}]")
    return "\n".join(lines) if lines else "无不一致"


def _parse_assessment_json(content: str) -> dict:
    json_str = content
    if "```json" in content:
        json_str = content.split("```json")[1].split("```")[0]
    elif "```" in content:
        json_str = content.split("```")[1].split("```")[0]
    try:
        return json.loads(json_str.strip())
    except json.JSONDecodeError:
        return {
            "diseases": [],
            "recommendations": [],
            "raw_output": content,
        }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_risk_assessor.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: add risk assessor agent with tool-calling support"
```

---

### Task 11: Report Generator Agent

**Files:**
- Create: `src/agents/report_generator.py`
- Create: `tests/test_report_generator.py`

- [ ] **Step 1: 写测试 test_report_generator.py**

```python
from src.agents.report_generator import report_generator_node


def test_report_generator_produces_markdown():
    state = {
        "image_findings": {"OD": "后极部散在出血", "OS": "未见明显异常"},
        "detection_data": {
            "OD": {"hemorrhage_count": 15, "microaneurysm_count": 23},
            "OS": {"hemorrhage_count": 0}
        },
        "lesion_comparison": {
            "OD": {"agreements": [{"lesion": "出血灶", "status": "一致"}], "divergences": []},
            "OS": {"agreements": [], "divergences": []}
        },
        "risk_assessment": {
            "diseases": [
                {
                    "disease": "糖尿病视网膜病变",
                    "eye": "OD",
                    "severity": "中度NPDR",
                    "imaging_evidence": ["后极部散在出血"],
                    "risk_factors": ["出血灶15处"],
                    "differential": ["RVO"]
                }
            ],
            "recommendations": [
                {"content": "建议行OCT检查", "level": "B", "source": "指南"}
            ]
        },
        "check_date": "2026-01-15"
    }

    result = report_generator_node(state)
    assert "report_markdown" in result
    markdown = result["report_markdown"]
    assert "超广角眼底检查报告" in markdown
    assert "2026-01-15" in markdown
    assert "影像所见" in markdown
    assert "后极部散在出血" in markdown
    assert "关键发现" in markdown
    assert "糖尿病视网膜病变" in markdown
    assert "中度NPDR" in markdown
    assert "病灶检测数据" in markdown
    assert "风险评估" in markdown or "疾病风险评估" in markdown
    assert "临床建议" in markdown
    assert "建议行OCT检查" in markdown


def test_report_generator_handles_empty_diseases():
    state = {
        "image_findings": {"OD": "未见明显异常"},
        "detection_data": {"OD": {}},
        "lesion_comparison": {"OD": {"agreements": [], "divergences": []}},
        "risk_assessment": {"diseases": [], "recommendations": []},
        "check_date": None
    }
    result = report_generator_node(state)
    assert "report_markdown" in result
    assert "未见明显异常" in result["report_markdown"]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_report_generator.py -v
```

- [ ] **Step 3: 实现 report_generator.py**

```python
from datetime import date


def report_generator_node(state: dict) -> dict:
    report_date = date.today().isoformat()
    check_date = state.get("check_date") or report_date
    image_findings = state.get("image_findings", {})
    detection_data = state.get("detection_data", {})
    lesion_comparison = state.get("lesion_comparison", {})
    risk_assessment = state.get("risk_assessment", {})

    markdown = _build_report(
        check_date=check_date,
        report_date=report_date,
        image_findings=image_findings,
        detection_data=detection_data,
        lesion_comparison=lesion_comparison,
        risk_assessment=risk_assessment,
    )

    return {"report_markdown": markdown}


def _build_report(
    check_date: str,
    report_date: str,
    image_findings: dict,
    detection_data: dict,
    lesion_comparison: dict,
    risk_assessment: dict,
) -> str:
    lines = []

    lines.append("# 超广角眼底检查报告\n")
    lines.append(f"**检查日期**：{check_date}　**报告日期**：{report_date}\n")
    lines.append("---\n")

    # 影像所见
    lines.append("## 影像所见\n")
    lines.append("| | OD（右眼） | OS（左眼） |")
    lines.append("|---|---|---|")
    lines.append("| 超广角眼底像 | [图像] | [图像] |\n")
    lines.append("> 影像所见 — 仅定性描述，不作定量判断\n")
    for eye in ("OD", "OS"):
        desc = image_findings.get(eye, "")
        eye_label = {"OD": "OD（右眼）", "OS": "OS（左眼）"}[eye]
        lines.append(f"**{eye_label}**：{desc}\n")

    # 关键发现
    lines.append("---\n")
    lines.append("## 关键发现\n")
    diseases = risk_assessment.get("diseases", [])
    if diseases:
        for d in diseases:
            eye = d.get("eye", "")
            disease = d.get("disease", "")
            severity = d.get("severity", "")
            sev_str = f"（{severity}）" if severity else ""
            lines.append(f"> **{eye}**：{disease}{sev_str}\n")
    else:
        lines.append("> 双眼未见明显异常改变\n")

    # 病灶检测数据
    lines.append("---\n")
    lines.append("## 病灶检测数据\n")
    if detection_data:
        all_keys = set()
        for eye_data in detection_data.values():
            all_keys.update(eye_data.keys())
        all_keys = sorted(all_keys)

        header = "| 检测指标 | " + " | ".join(detection_data.keys()) + " |"
        lines.append(header)
        sep = "|" + "---|" * (len(detection_data) + 1)
        lines.append(sep)

        KEY_LABELS = {
            "hemorrhage_count": "出血灶（处）",
            "microaneurysm_count": "微动脉瘤（个）",
            "hard_exudate_count": "硬性渗出（处）",
            "cotton_wool_spot_count": "棉绒斑（处）",
            "neovascularization_present": "新生血管",
            "drusen_count": "玻璃膜疣（个）",
            "pigment_epithelial_detachment": "PED",
            "subretinal_fluid": "视网膜下积液",
            "vitreous_hemorrhage": "玻璃体积血",
            "retinal_tear": "视网膜裂孔",
            "retinal_detachment": "视网膜脱离",
        }

        for key in all_keys:
            label = KEY_LABELS.get(key, key)
            row = f"| {label} |"
            for eye in detection_data.keys():
                val = detection_data[eye].get(key, "—")
                if isinstance(val, bool):
                    row += f" {'是' if val else '—'} |"
                else:
                    row += f" {val} |"
            lines.append(row)

    # 定性分析分歧
    has_divergence = False
    for eye, comp in lesion_comparison.items():
        if comp.get("divergences"):
            has_divergence = True
    if has_divergence:
        lines.append("\n> ⚠ **定性分析分歧**：")
        for eye, comp in lesion_comparison.items():
            for d in comp.get("divergences", []):
                lines.append(f"> *   {eye}：{d.get('description', '')}——{d.get('terminology', '')}")
        lines.append("")

    # 疾病风险评估
    lines.append("---\n")
    lines.append("## 疾病风险评估\n")
    if diseases:
        for d in diseases:
            eye = d.get("eye", "")
            disease = d.get("disease", "")
            severity = d.get("severity", "")
            evidence = d.get("imaging_evidence", [])
            risks = d.get("risk_factors", [])
            diff = d.get("differential", [])

            lines.append(f"### {eye}：{disease}\n")
            lines.append("| | |")
            lines.append("|---|---|")
            sev_str = f"**分期评估** | {severity}" if severity else ""
            if sev_str:
                lines.append(sev_str)
            if evidence:
                lines.append(f"**影像依据** | {'；'.join(evidence)}")
            if risks:
                lines.append(f"**风险因素** | {'；'.join(risks)}")
            if diff:
                lines.append(f"**鉴别诊断** | {'；'.join(diff)}")
            lines.append("")
    else:
        lines.append("未见需要评估的高风险疾病。建议定期眼科体检。\n")

    # 临床建议
    lines.append("---\n")
    lines.append("## 临床建议\n")
    recommendations = risk_assessment.get("recommendations", [])
    if recommendations:
        lines.append("| # | 建议 | 等级 | 依据 |")
        lines.append("|---|---|---|---|")
        for i, rec in enumerate(recommendations, 1):
            content = rec.get("content", "")
            level = rec.get("level", "")
            source = rec.get("source", "")
            lines.append(f"| {i} | {content} | {level} | {source} |")
        lines.append("")
    else:
        lines.append("无需特殊干预。\n")

    lines.append("---\n")
    lines.append("**报告医师**：________　**审核医师**：________\n")

    return "\n".join(lines)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_report_generator.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: add report generator agent with markdown template"
```

---

### Task 12: Review Gate + PDF Renderer

**Files:**
- Create: `src/agents/review_gate.py`
- Create: `src/report/pdf_renderer.py`
- Create: `tests/test_pdf_renderer.py`
- Create: `tests/test_review_gate.py`

- [ ] **Step 1: 写测试 test_review_gate.py**

```python
from src.agents.review_gate import review_gate_node


def test_review_gate_passes_through_markdown():
    state = {"report_markdown": "# 测试报告\n内容"}
    result = review_gate_node(state)
    assert result == {}


def test_review_gate_returns_state():
    state = {"report_markdown": "# 测试报告"}
    result = review_gate_node(state)
    assert isinstance(result, dict)
```

- [ ] **Step 2: 写测试 test_pdf_renderer.py**

```python
import os
import tempfile
from src.report.pdf_renderer import pdf_renderer_node


def test_pdf_renderer_creates_pdf():
    markdown = "# 测试报告\n\n这是一份测试报告。"
    with tempfile.TemporaryDirectory() as tmpdir:
        state = {
            "report_markdown": markdown,
            "report_pdf_path": ""
        }
        result = pdf_renderer_node(state, output_dir=tmpdir)
        pdf_path = result["report_pdf_path"]
        assert os.path.isfile(pdf_path)
        assert pdf_path.endswith(".pdf")
        assert os.path.getsize(pdf_path) > 0


def test_pdf_renderer_also_saves_markdown():
    markdown = "# 测试报告\n内容"
    with tempfile.TemporaryDirectory() as tmpdir:
        state = {"report_markdown": markdown, "report_pdf_path": ""}
        result = pdf_renderer_node(state, output_dir=tmpdir)
        assert os.path.isfile(result["report_pdf_path"])
```

- [ ] **Step 3: 运行测试确认失败**

```bash
python -m pytest tests/test_review_gate.py tests/test_pdf_renderer.py -v
```

- [ ] **Step 4: 实现 review_gate.py**

```python
from rich.console import Console
from rich.markdown import Markdown


console = Console()


def review_gate_node(state: dict) -> dict:
    markdown = state.get("report_markdown", "")
    console.print(Markdown(markdown))
    console.print("\n" + "=" * 60)
    console.print("[bold yellow]以上为报告草稿，请审核。[/bold yellow]")
    confirm = input("确认生成终版报告？(y/n) [y]: ").strip().lower()
    if confirm in ("n", "no"):
        console.print("[bold red]已取消。[/bold red]")
        raise SystemExit(0)
    console.print("[bold green]确认，生成终版报告...[/bold green]")
    return {}
```

- [ ] **Step 5: 实现 pdf_renderer.py**

```python
import os
from datetime import datetime
from weasyprint import HTML
import markdown


def markdown_to_html(md_text: str) -> str:
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<style>
  body {{ font-family: "SimSun", "STSong", "Noto Serif CJK SC", serif; font-size: 12pt; line-height: 1.6; margin: 2cm; }}
  h1 {{ font-size: 18pt; text-align: center; }}
  h2 {{ font-size: 14pt; border-bottom: 1px solid #333; padding-bottom: 4px; }}
  h3 {{ font-size: 13pt; }}
  table {{ border-collapse: collapse; width: 100%; margin: 8px 0; }}
  th, td {{ border: 1px solid #666; padding: 6px 10px; text-align: left; }}
  th {{ background-color: #f0f0f0; }}
  blockquote {{ border-left: 3px solid #c0392b; padding-left: 12px; color: #333; background: #fff5f5; margin: 8px 0; }}
  hr {{ border: none; border-top: 1px solid #ccc; }}
  .warning {{ color: #c0392b; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""


def pdf_renderer_node(state: dict, output_dir: str | None = None) -> dict:
    if output_dir is None:
        output_dir = os.getcwd()

    report_date = datetime.now().strftime("%Y%m%d_%H%M%S")
    markdown_content = state.get("report_markdown", "")

    md_path = os.path.join(output_dir, f"report_{report_date}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(markdown_content)

    pdf_path = os.path.join(output_dir, f"report_{report_date}.pdf")
    html_content = markdown_to_html(markdown_content)
    HTML(string=html_content).write_pdf(pdf_path)

    return {"report_pdf_path": pdf_path}
```

- [ ] **Step 6: 运行测试确认通过**

```bash
python -m pytest tests/test_review_gate.py tests/test_pdf_renderer.py -v
```

- [ ] **Step 7: Commit**

```bash
git add -A && git commit -m "feat: add review gate and PDF renderer"
```

---

### Task 13: LangGraph Workflow 组装

**Files:**
- Create: `src/graph/workflow.py`
- Create: `tests/test_workflow.py`

- [ ] **Step 1: 写测试 test_workflow.py**

```python
import os
import json
import tempfile
from unittest.mock import patch, MagicMock
from src.graph.state import ReportState
from src.graph.workflow import build_workflow, run_workflow


def test_build_workflow_returns_compiled_graph():
    config = {
        "vision": {
            "provider": "cloud",
            "cloud": {"model": "test-model", "model_provider": "openai", "temperature": 0}
        },
        "report": {"auto_mode": True}
    }
    from src.knowledge.loader import KnowledgeLoader
    loader = KnowledgeLoader()
    graph = build_workflow(config, loader)
    assert graph is not None
    assert hasattr(graph, "invoke")


@patch("src.vision.provider.init_chat_model")
def test_run_workflow_auto_mode(mock_init):
    mock_vision = MagicMock()
    mock_vision.analyze.return_value = "OD：未见异常。\nOS：未见异常。"
    mock_init.return_value = mock_vision

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value = mock_llm
    mock_llm.invoke.return_value = MagicMock(
        content='```json\n{"diseases": [], "recommendations": []}\n```'
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        from PIL import Image
        od_path = os.path.join(tmpdir, "od.jpg")
        os_path = os.path.join(tmpdir, "os.jpg")
        Image.new("RGB", (100, 100)).save(od_path)
        Image.new("RGB", (100, 100)).save(os_path)

        detection_path = os.path.join(tmpdir, "detection.json")
        with open(detection_path, "w") as f:
            json.dump({"OD": {"hemorrhage_count": 0}, "OS": {"hemorrhage_count": 0}}, f)

        output_dir = os.path.join(tmpdir, "output")
        os.makedirs(output_dir)

        from src.knowledge.loader import KnowledgeLoader
        loader = KnowledgeLoader()

        state = ReportState(
            image_paths={"OD": od_path, "OS": os_path},
            detection_data={"OD": {"hemorrhage_count": 0}, "OS": {"hemorrhage_count": 0}},
            mode="auto",
            check_date=None,
            image_findings={},
            lesion_comparison={},
            risk_assessment={"diseases": [], "recommendations": []},
            report_markdown="",
            report_pdf_path="",
        )

        result = run_workflow(state, mock_llm, loader, output_dir)
        assert result["report_markdown"]
        assert result["report_pdf_path"]
        assert os.path.isfile(result["report_pdf_path"])
```

- [ ] **Step 2: 运行测试确认失败**

```bash
python -m pytest tests/test_workflow.py -v
```

- [ ] **Step 3: 实现 workflow.py**

```python
from langgraph.graph import StateGraph, END
from src.graph.state import ReportState
from src.vision.provider import create_vision_provider
from src.agents.image_analyzer import image_analyzer_node
from src.agents.lesion_comparator import lesion_comparator_node
from src.agents.risk_assessor import risk_assessor_node
from src.agents.report_generator import report_generator_node
from src.agents.review_gate import review_gate_node
from src.report.pdf_renderer import pdf_renderer_node
from src.knowledge.loader import KnowledgeLoader


def build_workflow(config: dict, loader: KnowledgeLoader):
    graph = StateGraph(ReportState)

    vision_provider = create_vision_provider(config)

    def _image_analyzer(state: ReportState) -> dict:
        return image_analyzer_node(state, vision_provider)

    graph.add_node("image_analyzer", _image_analyzer)
    graph.add_node("lesion_comparator", lesion_comparator_node)

    def _risk_assessor(state: ReportState) -> dict:
        from langchain.chat_models import init_chat_model
        report_cfg = config.get("report", {})
        model = init_chat_model(
            config["vision"]["cloud"]["model"],
            model_provider=config["vision"]["cloud"]["model_provider"],
        )
        return risk_assessor_node(state, model, loader)

    graph.add_node("risk_assessor", _risk_assessor)
    graph.add_node("report_generator", report_generator_node)
    graph.add_node("review_gate", review_gate_node)

    def _pdf_renderer(state: ReportState, config_runtime=None) -> dict:
        # Use config or runtime to get output_dir
        return pdf_renderer_node(state)

    graph.add_node("pdf_renderer", _pdf_renderer)

    graph.set_entry_point("image_analyzer")
    graph.add_edge("image_analyzer", "lesion_comparator")
    graph.add_edge("lesion_comparator", "risk_assessor")
    graph.add_edge("risk_assessor", "report_generator")

    def route_after_report(state: ReportState) -> str:
        if state.get("mode") == "review":
            return "review_gate"
        return "pdf_renderer"

    graph.add_conditional_edges("report_generator", route_after_report, {
        "review_gate": "review_gate",
        "pdf_renderer": "pdf_renderer",
    })
    graph.add_edge("review_gate", "pdf_renderer")
    graph.add_edge("pdf_renderer", END)

    return graph.compile()


def run_workflow(
    state: ReportState,
    llm_model=None,
    loader: KnowledgeLoader | None = None,
    output_dir: str | None = None,
) -> dict:
    if loader is None:
        loader = KnowledgeLoader()

    from langchain.chat_models import init_chat_model

    vision_provider = create_vision_provider({
        "vision": {
            "provider": "cloud",
            "cloud": {"model": "deepseek-chat", "model_provider": "deepseek", "temperature": 0.3}
        }
    })

    # Step 1: image_analyzer
    result = image_analyzer_node(state, vision_provider)
    state.update(result)

    # Step 2: lesion_comparator
    result = lesion_comparator_node(state)
    state.update(result)

    # Step 3: risk_assessor
    if llm_model is None:
        llm_model = init_chat_model("deepseek-chat", model_provider="deepseek")
    result = risk_assessor_node(state, llm_model, loader)
    state.update(result)

    # Step 4: report_generator
    result = report_generator_node(state)
    state.update(result)

    # Step 5: review gate or pdf
    if state.get("mode") == "review":
        review_gate_node(state)

    # Step 6: pdf_renderer
    result = pdf_renderer_node(state, output_dir=output_dir)
    state.update(result)

    return state
```

- [ ] **Step 4: 运行测试确认通过**

```bash
python -m pytest tests/test_workflow.py -v
```

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: assemble LangGraph workflow with conditional routing"
```

---

### Task 14: CLI 入口

**Files:**
- Create: `main.py`

- [ ] **Step 1: 实现 main.py**

```python
#!/usr/bin/env python3
"""超广角眼底检查报告生成系统 — CLI 入口"""

import json
import os
import sys
import click
from rich.console import Console
from langchain.chat_models import init_chat_model

from src.graph.state import ReportState
from src.graph.workflow import run_workflow
from src.knowledge.loader import KnowledgeLoader
from src.utils.config import load_config


console = Console()


@click.command()
@click.option("--od", "od_path", default=None, help="右眼（OD）超广角眼底图像路径")
@click.option("--os", "os_path", default=None, help="左眼（OS）超广角眼底图像路径")
@click.option("--detection", "detection_path", required=True, help="病灶检测 JSON 文件路径")
@click.option("--config", "config_path", default=None, help="配置文件路径（默认 config.yaml）")
@click.option("--mode", "mode", default="auto", type=click.Choice(["auto", "review"]), help="运行模式：auto 全自动 / review 半自动确认")
@click.option("--output", "output_dir", default=".", help="输出目录")
@click.option("--exam-date", "exam_date", default=None, help="检查日期（YYYY-MM-DD），默认当日")
def main(od_path, os_path, detection_path, config_path, mode, output_dir, exam_date):
    """超广角眼底检查报告生成系统"""

    # 加载配置
    config = load_config(config_path)
    console.print(f"[bold]配置文件加载完成[/bold]")

    # 加载病灶检测数据
    with open(detection_path, "r", encoding="utf-8") as f:
        detection_data = json.load(f)
    console.print(f"[bold]病灶检测数据加载完成[/bold]")

    # 构建图像路径
    image_paths = {}
    if od_path and os.path.isfile(od_path):
        image_paths["OD"] = od_path
    if os_path and os.path.isfile(os_path):
        image_paths["OS"] = os_path

    if not image_paths:
        console.print("[bold red]错误：未提供有效图像路径。至少需要 --od 或 --os 之一。[/bold red]")
        sys.exit(1)

    console.print(f"[bold]图像加载完成：{list(image_paths.keys())}[/bold]")

    # 加载知识库
    loader = KnowledgeLoader()
    diseases = loader.load_diseases()
    console.print(f"[bold]知识库加载完成：{len(diseases)} 种疾病[/bold]")

    # 初始化模型
    vision_cfg = config["vision"]
    if vision_cfg["provider"] == "cloud":
        model_name = vision_cfg["cloud"]["model"]
        model_provider = vision_cfg["cloud"]["model_provider"]
    else:
        model_name = vision_cfg["local"]["model"]
        model_provider = "openai"

    llm_model = init_chat_model(model_name, model_provider=model_provider)
    console.print(f"[bold]模型初始化完成：{model_name}[/bold]")

    # 构建初始状态
    state = ReportState(
        image_paths=image_paths,
        detection_data=detection_data,
        mode=mode,
        check_date=exam_date,
        image_findings={},
        lesion_comparison={},
        risk_assessment={"diseases": [], "recommendations": []},
        report_markdown="",
        report_pdf_path="",
    )

    # 运行流水线
    console.print(f"\n[bold green]开始生成报告（模式：{mode}）...[/bold green]\n")

    try:
        result = run_workflow(state, llm_model, loader, output_dir)
    except SystemExit:
        return

    console.print(f"\n[bold green]报告生成完成！[/bold green]")
    console.print(f"  Markdown: {output_dir}/report_*.md")
    console.print(f"  PDF: {result['report_pdf_path']}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 验证 CLI 可执行**

```bash
python main.py --help
```
Expected: 输出 CLI 帮助信息

- [ ] **Step 3: Commit**

```bash
git add -A && git commit -m "feat: add CLI entry point with Click and Rich"
```

---

### Task 15: 集成测试

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: 写集成测试**

```python
import os
import json
import tempfile
from unittest.mock import patch, MagicMock
from PIL import Image

from src.graph.workflow import run_workflow
from src.graph.state import ReportState
from src.knowledge.loader import KnowledgeLoader


@patch("src.agents.risk_assessor.init_chat_model")
@patch("src.vision.provider.init_chat_model")
@patch("langchain.chat_models.init_chat_model")
def test_full_pipeline_integration(mock_llm, mock_vision, mock_risk_llm):
    """端到端集成测试：模拟完整流水线"""
    mock_vision_model = MagicMock()
    mock_vision_model.analyze.return_value = (
        "OD（右眼）：后极部散在点片状出血（约十余处），颞侧可见硬性渗出灶，"
        "红外像提示黄斑区囊样水肿样改变。周边部未见明显异常。\n"
        "OS（左眼）：黄斑区局限性浆液性脱离样改变，余后极部及周边部未见明显异常。"
    )
    mock_vision.return_value = mock_vision_model

    mock_risk = MagicMock()
    mock_risk.bind_tools.return_value = mock_risk
    mock_risk.invoke.return_value = MagicMock(
        content="""```json
{
  "diseases": [
    {
      "disease": "糖尿病视网膜病变",
      "eye": "OD",
      "severity": "中度NPDR",
      "imaging_evidence": ["后极部散在点片状出血", "硬性渗出"],
      "risk_factors": ["出血灶15处，微动脉瘤23个"],
      "differential": ["视网膜静脉阻塞", "高血压视网膜病变"]
    },
    {
      "disease": "中心性浆液性脉络膜视网膜病变",
      "eye": "OS",
      "severity": "CSR待排",
      "imaging_evidence": ["黄斑区局限性浆液性脱离"],
      "risk_factors": [],
      "differential": ["湿性AMD", "PCV"]
    }
  ],
  "recommendations": [
    {"content": "建议行OCT+OCTA检查明确黄斑水肿及微血管状态", "level": "B", "source": "中国DR诊疗指南(2024)"},
    {"content": "建议行FFA检查明确无灌注区范围", "level": "A", "source": "中国DR诊疗指南(2024)"},
    {"content": "若OCT确认CME，行抗VEGF治疗", "level": "B", "source": "Protocol T"},
    {"content": "严格血糖控制（HbA1c<7%），血压<130/80mmHg", "level": "A", "source": "DCCT/UKPDS"},
    {"content": "OS建议3月内复查（若CSR未吸收）", "level": "B", "source": "中国CSC诊疗专家共识"},
    {"content": "眼科随访OD 1-3月内复查", "level": "B", "source": "中国DR诊疗指南(2024)"}
  ]
}
```"""
    )
    mock_risk_llm.return_value = mock_risk
    mock_llm.return_value = mock_risk

    with tempfile.TemporaryDirectory() as tmpdir:
        od_path = os.path.join(tmpdir, "od.jpg")
        os_path = os.path.join(tmpdir, "os.jpg")
        Image.new("RGB", (200, 200), color="black").save(od_path)
        Image.new("RGB", (200, 200), color="black").save(os_path)

        detection_data = {
            "OD": {
                "hemorrhage_count": 15,
                "microaneurysm_count": 23,
                "hard_exudate_count": 8,
                "cotton_wool_spot_count": 1,
                "neovascularization_present": False,
                "drusen_count": 0,
                "pigment_epithelial_detachment": False,
                "subretinal_fluid": False,
                "vitreous_hemorrhage": False,
                "retinal_tear": False,
                "retinal_detachment": False,
            },
            "OS": {
                "hemorrhage_count": 2,
                "microaneurysm_count": 1,
                "hard_exudate_count": 0,
                "cotton_wool_spot_count": 0,
                "neovascularization_present": False,
                "drusen_count": 0,
                "pigment_epithelial_detachment": False,
                "subretinal_fluid": False,
                "vitreous_hemorrhage": False,
                "retinal_tear": False,
                "retinal_detachment": False,
            },
        }

        output_dir = os.path.join(tmpdir, "output")
        os.makedirs(output_dir)

        state = ReportState(
            image_paths={"OD": od_path, "OS": os_path},
            detection_data=detection_data,
            mode="auto",
            check_date="2026-01-15",
            image_findings={},
            lesion_comparison={},
            risk_assessment={"diseases": [], "recommendations": []},
            report_markdown="",
            report_pdf_path="",
        )

        result = run_workflow(state, mock_risk, KnowledgeLoader(), output_dir)

        assert result["report_markdown"]
        assert result["report_pdf_path"]
        assert os.path.isfile(result["report_pdf_path"])

        markdown = result["report_markdown"]
        assert "超广角眼底检查报告" in markdown
        assert "糖尿病视网膜病变" in markdown
        assert "中度NPDR" in markdown
        assert "CSR待排" in markdown
        assert "OCT" in markdown
        assert "FFA" in markdown
        assert "抗VEGF" in markdown
        assert "2026-01-15" in markdown

        assert "影像所见" in markdown
        assert "关键发现" in markdown
        assert "病灶检测数据" in markdown
        assert "风险评估" in markdown or "疾病风险评估" in markdown
        assert "临床建议" in markdown

        print("Integration test PASSED")
        print(f"Report markdown length: {len(markdown)} chars")
        print(f"PDF path: {result['report_pdf_path']}")
```

- [ ] **Step 2: 运行集成测试**

```bash
python -m pytest tests/test_integration.py -v -s
```
Expected: PASS

- [ ] **Step 3: 运行所有测试**

```bash
python -m pytest tests/ -v
```
Expected: 所有测试通过

- [ ] **Step 4: Commit**

```bash
git add -A && git commit -m "test: add full pipeline integration test"
```

---

## Self-Review Checklist

1. **Spec coverage** — 每个 spec 章节都有对应 Task：架构(T3/T13)、多模态抽象层(T4)、知识引擎(T5/T6/T7)、报告模板(T11)、CLI(T14)、测试策略(T1-T15)
2. **Placeholder scan** — 所有 Task 中的代码均为完整实现，无 TBD/TODO
3. **Type consistency** — ReportState(T3) 字段名在 workflow(T13)、CLI(T14)、各 agent(T8-T12) 中保持一致

## Notes

- Task 6 仅包含 8 种疾病的初始知识库 YAML，后续可扩展更多疾病
- Task 7 中文献/指南检索为 Stub 实现，使用 `init_chat_model` 和模型 function calling 时降级到本地知识库内容
- PDF 渲染依赖 WeasyPrint，需系统安装依赖库（macOS: `brew install cairo pango gdk-pixbuf libffi`）
