import json
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage
from langchain_core.language_models import BaseChatModel
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from src.knowledge.loader import KnowledgeLoader
from src.agents.image_analyzer import format_finding_text


class EyeRiskAssessment(BaseModel):
    risk_level: str = Field(description="风险等级：low/medium/high/critical")
    urgency: str = Field(description="紧急程度：常规/亚紧急/紧急/危急")
    disease_suspected: list[str] = Field(description="可能疾病列表")
    evidence_level: str = Field(description="证据等级：A/B/C")
    summary: str = Field(description="风险总结，不超过20字")
    follow_up: str = Field(description="临床建议及随访建议，包含时间窗口")
    referral_needed: bool = Field(description="是否需要转诊")
    referral_reason: str = Field(description="转诊原因")


RISK_ASSESSMENT_PROMPT = """你是一名资深眼科医师，负责超广角眼底图像分析后的风险评估。请结合以下信息进行风险分级和临床决策支持。

你将收到：
1. 影像定性分析结果（image_findings）：来自多模态大模型的定性描述
2. 病变检测数据（detection_data）：来自定量检测系统的结构化数据
3. 对比分析结果（lesion_comparison）：模型分析 vs 检测数据的一致性/分歧

你有两个可用工具：
- PubmedQueryRun：搜索PubMed学术文献证据
- DuckDuckGoSearchRun：搜索网络专业的眼科临床指南建议

分析步骤：
1. 基于影像发现和检测数据，分析得出可能相关的疾病
2. 如有需要，调用 PubmedQueryRun 搜索最新文献证据
3. 如有需要，调用 DuckDuckGoSearchRun 搜索临床指南
4. 判断是否需要紧急转诊
5. 总结风险并进行风险分级
6. 从专业、严谨的角度总结临床建议或随诊建议，必要时可进行搜索以获取更多信息

风险分级标准：
- low：未见明显异常或仅为非病理性改变
- medium：存在明确病变但无紧急风险（如非增殖期DR、干性AMD、孤立性CSR等）
- high：存在需尽快（1-4周内）干预的病变（如增殖期DR、湿性AMD、新发RVO等）
- critical：需要紧急处理（如孔源性视网膜脱离、急性视网膜中央动脉阻塞等）

最终输出必须是严格JSON格式（无额外文字）：
{
  "risk_level": "low/medium/high/critical",
  "urgency": "常规/亚紧急/紧急/危急",
  "disease_suspected": ["疾病1", "疾病2"],
  "evidence_level": "A/B/C",
  "summary": "风险总结",
  "follow_up": "临床治疗及随访建议，包含时间窗口",
  "referral_needed": false,
  "referral_reason": ""
}

约束：
1. disease_suspected 必须基于知识库或文献搜索结果，不能凭空编造
2. risk_level 和 urgency 必须匹配
4. follow_up 必须专业倾向于输出临床干预建议：比如补充OCT/OCTA检查，抗VEGF治疗等推荐专业的治疗建议"""

RISK_LEVEL_MAP = {
    "low": "常规",
    "medium": "亚紧急",
    "high": "紧急",
    "critical": "危急",
}


def _build_context(eye: str, finding, detection: dict, comparison: dict) -> str:
    finding_text = format_finding_text(finding)
    return f"""当前分析：{eye}眼

**影像定性分析：**
{finding_text}

**定量检测数据：**
{json.dumps(detection, ensure_ascii=False, indent=2)}

**模型-检测对比：**
一致性发现：{json.dumps(comparison.get("agreements", []), ensure_ascii=False)}
分歧项：{json.dumps(comparison.get("divergences", []), ensure_ascii=False)}

请根据以上信息进行风险分层和临床决策支持。"""


def risk_assessor_node(state: dict, loader: KnowledgeLoader, agent) -> dict:
    image_findings = state.get("image_findings", {})
    if not image_findings:
        return {}

    lesion_comparison = state.get("lesion_comparison", {})
    detection_data = state.get("detection_data", {})

    eyes = list(image_findings.keys())
    risk_assessment = {}

    for eye in eyes:
        finding = image_findings.get(eye, "")
        finding_text = format_finding_text(finding)
        detection = detection_data.get(eye, {})
        comparison = lesion_comparison.get(eye, {"agreements": [], "divergences": []})

        try:
            result = agent.invoke({
                "messages": [HumanMessage(content=_build_context(eye, finding, detection, comparison))]
            })
            risk_assessment[eye] = _extract_from_last_message(result)
        except Exception:
            risk_assessment[eye] = _rule_based_risk(finding_text, detection, comparison)

        if not risk_assessment[eye].get("disease_suspected"):
            diseases = loader.load_diseases()
            for d in diseases:
                for kw in d.imaging_findings:
                    if kw and kw in finding_text:
                        if d.disease not in risk_assessment[eye]["disease_suspected"]:
                            risk_assessment[eye]["disease_suspected"].append(d.disease)
                if len(risk_assessment[eye]["disease_suspected"]) >= 3:
                    break

    return {"risk_assessment": risk_assessment}


def _extract_from_last_message(result: dict) -> dict:
    structured = result.get("structured_response")
    if structured is not None:
        return _pydantic_to_dict(structured)
    messages = result.get("messages", [])
    if messages:
        text = messages[-1].content if hasattr(messages[-1], "content") else str(messages[-1])
        return _parse_risk_response(text, "")
    return _default_risk()


def _pydantic_to_dict(model: EyeRiskAssessment) -> dict:
    return {
        "risk_level": model.risk_level,
        "urgency": model.urgency,
        "disease_suspected": model.disease_suspected,
        "evidence_level": model.evidence_level,
        "summary": model.summary,
        "follow_up": model.follow_up,
        "referral_needed": model.referral_needed,
        "referral_reason": model.referral_reason,
    }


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
        return _default_risk()


def _default_risk() -> dict:
    return {
        "risk_level": "low",
        "urgency": "常规",
        "disease_suspected": [],
        "evidence_level": "B",
        "summary": "分析失败，请人工审核",
        "follow_up": "建议定期复查",
        "referral_needed": False,
        "referral_reason": "",
    }


def _rule_based_risk(finding: str, detection: dict, comparison: dict) -> dict:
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
    if any(kw in finding_lower for kw in critical_keywords):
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
        "referral_reason": f"风险等级 {risk} 建议转诊" if risk in ("high", "critical") else "",
    }


def _suggest_follow_up(risk: str) -> str:
    follow_ups = {
        "low": "1年随访复查",
        "medium": "3-6个月随访复查",
        "high": "1-2周内专科就诊",
        "critical": "立即急诊处理",
    }
    return follow_ups.get(risk, "定期复查")


def create_risk_llm(config: dict) -> BaseChatModel:
    risk_cfg = config["risk_assessment"]
    model = risk_cfg["model"]
    model_provider = risk_cfg["model_provider"]
    temperature = risk_cfg.get("temperature", 0)
    base_url = risk_cfg.get("base_url")
    kwargs = {}
    if base_url:
        kwargs["base_url"] = base_url
    return init_chat_model(
        model, model_provider=model_provider, temperature=temperature, **kwargs,
    )


def create_risk_agent(config: dict, tools: list):
    llm = create_risk_llm(config)
    return create_agent(
        llm,
        tools,
        system_prompt=RISK_ASSESSMENT_PROMPT,
        response_format=EyeRiskAssessment,
    )
