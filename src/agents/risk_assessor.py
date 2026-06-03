import json
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from src.knowledge.loader import KnowledgeLoader


RISK_ASSESSMENT_PROMPT = """你是一名资深眼科医师，负责超广角眼底图像分析后的风险评估。请结合以下信息对每只眼睛进行风险分级和临床决策支持。

你将收到：
1. 影像定性分析结果（image_findings）：来自多模态大模型的定性描述
2. 病变检测数据（detection_data）：来自定量检测系统的结构化数据
3. 对比分析结果（lesion_comparison）：模型分析 vs 检测数据的一致性/分歧

你有三个可用工具：
- search_local_kb：搜索本地眼科知识库（疾病、病理、诊断标准）
- search_literature：搜索学术文献证据（当前为存根）
- search_guidelines：搜索临床指南建议（当前为存根）

分析步骤：
1. 对每只眼睛，基于影像发现和检测数据，调用 search_local_kb 查找可能相关的疾病
2. 判断是否需要紧急转诊
3. 进行风险分层

风险分级标准：
- low：未见明显异常或仅为非病理性改变
- medium：存在明确病变但无紧急风险（如非增殖期DR、干性AMD、孤立性CSR等）
- high：存在需尽快（1-4周内）干预的病变（如增殖期DR、湿性AMD、新发RVO等）
- critical：需要紧急处理（如孔源性视网膜脱离、急性视网膜中央动脉阻塞等）

输出格式（严格 JSON，无额外文字）：

{
  "OD": {
    "risk_level": "low/medium/high/critical",
    "urgency": "常规/亚紧急/紧急/危急",
    "disease_suspected": ["疾病1", "疾病2"],
    "evidence_level": "A/B/C",
    "summary": "双眼风险总结，不超过20字",
    "follow_up": "随访建议，包含时间窗口",
    "referral_needed": false,
    "referral_reason": ""
  },
  "OS": {
    "risk_level": "...",
    "urgency": "...",
    "disease_suspected": [...],
    "evidence_level": "...",
    "summary": "不超过20字",
    "follow_up": "...",
    "referral_needed": false,
    "referral_reason": ""
  }
}

约束：
1. 仅输出 JSON，严禁任何额外文字或注释
2. disease_suspected 必须基于知识库搜索结果，不能凭空编造
3. risk_level 和 urgency 必须匹配
4. 如果影像发现为空（无图像），输出空数组 []
5. summary 必须 ≤20 字
"""

RISK_LEVEL_MAP = {
    "low": "常规",
    "medium": "亚紧急",
    "high": "紧急",
    "critical": "危急",
}

EVIDENCE_LEVELS = {"A", "B", "C"}

RISK_LEVELS = {"low", "medium", "high", "critical"}


def risk_assessor_node(state: dict, tools: list, loader: KnowledgeLoader) -> dict:
    image_findings = state.get("image_findings", {})
    if not image_findings:
        return {}

    lesion_comparison = state.get("lesion_comparison", {})
    detection_data = state.get("detection_data", {})

    eyes = list(image_findings.keys())
    risk_assessment = {}

    for eye in eyes:
        finding = image_findings.get(eye, "")
        detection = detection_data.get(eye, {})
        comparison = lesion_comparison.get(eye, {"agreements": [], "divergences": []})

        context = f"""**{eye}眼分析数据**

**影像定性分析：**
{finding}

**定量检测数据：**
{json.dumps(detection, ensure_ascii=False, indent=2)}

**模型-检测对比：**
一致性发现：{json.dumps(comparison.get("agreements", []), ensure_ascii=False)}
分歧项：{json.dumps(comparison.get("divergences", []), ensure_ascii=False)}

请根据以上信息进行风险分层和临床决策支持。务必调用 search_local_kb 查找相关疾病。"""

        try:
            llm = ChatOpenAI(model="gpt-4o", temperature=0).bind_tools(tools)
            response = llm.invoke([
                SystemMessage(content=RISK_ASSESSMENT_PROMPT),
                HumanMessage(content=context)
            ])
            parsed = _parse_risk_response(response.content, eye)
            if not parsed.get("disease_suspected"):
                diseases = loader.load_diseases()
                for d in diseases:
                    for kw in d.imaging_findings:
                        if kw and kw in finding:
                            if d.disease not in parsed["disease_suspected"]:
                                parsed["disease_suspected"].append(d.disease)
                    if len(parsed["disease_suspected"]) >= 3:
                        break

            risk_assessment[eye] = parsed
        except Exception as e:
            risk_assessment[eye] = _rule_based_risk(finding, detection, comparison)

    return {"risk_assessment": risk_assessment}


def _parse_risk_response(text: str, eye: str) -> dict:
    try:
        text = text.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])
        data = json.loads(text)
        eye_data = data.get(eye, data)
        eye_data.setdefault("risk_level", "low")
        eye_data.setdefault("urgency", "常规")
        eye_data.setdefault("disease_suspected", [])
        eye_data.setdefault("evidence_level", "B")
        eye_data.setdefault("summary", "未见明显异常")
        eye_data.setdefault("follow_up", "建议定期复查")
        eye_data.setdefault("referral_needed", False)
        eye_data.setdefault("referral_reason", "")
        return eye_data
    except (json.JSONDecodeError, KeyError):
        return {
            "risk_level": "low",
            "urgency": "常规",
            "disease_suspected": [],
            "evidence_level": "B",
            "summary": "分析失败，请人工审核",
            "follow_up": "建议定期复查",
            "referral_needed": False,
            "referral_reason": ""
        }


def _rule_based_risk(finding: str, detection: dict, comparison: dict) -> dict:
    """Fallback rule-based risk when LLM unavailable."""
    finding_lower = finding.lower()
    detection_values = list(detection.values())
    has_detections = any(
        (isinstance(v, bool) and v) or (isinstance(v, (int, float)) and v > 0)
        for v in detection_values
    )

    critical_keywords = ["孔源性视网膜脱离", "视网膜中央动脉阻塞", "眼内炎"]
    high_keywords = ["增殖期", "新生血管", "静脉阻塞", "湿性", "脱离"]
    medium_keywords = ["出血", "渗出", "水肿", "毛细血管瘤", "玻璃膜疣"]
    normal_keywords = ["未见明显异常", "未见异常", "正常"]

    risk = "low"
    if any(kw in finding_lower for kw in normal_keywords):
        if has_detections:
            risk = "low"
        else:
            risk = "low"
    elif any(kw in finding_lower for kw in critical_keywords):
        risk = "critical"
    elif any(kw in finding_lower for kw in high_keywords):
        risk = "high"
    elif any(kw in finding_lower for kw in medium_keywords) or has_detections:
        risk = "medium"

    disease_suspected = []
    if "出血" in finding_lower and "微动脉瘤" in finding_lower:
        disease_suspected.append("糖尿病视网膜病变")

    return {
        "risk_level": risk,
        "urgency": RISK_LEVEL_MAP.get(risk, "常规"),
        "disease_suspected": disease_suspected,
        "evidence_level": "C",
        "summary": f"风险等级: {risk}",
        "follow_up": _suggest_follow_up(risk),
        "referral_needed": risk in ("high", "critical"),
        "referral_reason": f"风险等级 {risk} 建议转诊" if risk in ("high", "critical") else ""
    }


def _suggest_follow_up(risk: str) -> str:
    follow_ups = {
        "low": "1年随访复查",
        "medium": "3-6个月随访复查",
        "high": "1-2周内专科就诊",
        "critical": "立即急诊处理"
    }
    return follow_ups.get(risk, "定期复查")
