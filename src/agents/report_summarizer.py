import json
from datetime import datetime
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models import BaseChatModel
from src.agents.image_analyzer import format_finding_text


SUMMARIZER_SYSTEM_PROMPT = """
# Role
你是一名资深眼底病专家。你的任务是将眼底影像分析结果转化为符合医学规范、精简表述的JSON格式眼底报告。

# Task
根据输入的左右眼影像所见、风险等级、疑似疾病、阳性病灶及整体诊断结论，综合分析以上核心信息并生成结构化报告。

# Core Constraints (最高优先级)
1. **绝对真实**：严禁编造任何未在输入中提及的疾病、病灶。
2. **精简表述**：若信息过多，必须合并同类项，仅保留核心的阳性体征和最高风险疾病。
3. **不确定性措辞**：对于未确诊的影像表现，必须使用“疑似”、“可疑”、“警惕”、“不除外”等词汇。
4. **条件前置**：涉及药物或手术建议时，必须以“若OCT确认...可考虑...”作为前提。
5. **固定结尾**：`clinical_advice` 字段必须以“请结合临床综合判断”结尾。

# Output Format
严格输出为以下JSON格式，不要包含任何Markdown代码块标记（如 ```json）或额外解释：
{
  "os_findings": "左眼核心阳性体征",
  "od_findings": "右眼核心阳性体征",
  "risk_text": "最高风险疾病提示及等级",
  "clinical_advice": "针对性临床建议，编号列表"
}

# Field Generation Rules
1. **os_findings / od_findings**：
   - 客观真实地描述左右眼影像所见的阳性体征。
   - 无病变眼底影像则表述未见明显异常。
   - 相似描述合并表述。
   - 对于不确定的病灶采用如“疑似格子样变性，警惕黄斑裂孔”等表述。
2. **risk_text**：
   - 基于影像可见结果，给出1-2个最相关的疑似疾病及风险等级。
3. **clinical_advice**：
   - 每条建议独立一行，格式为"数字. 建议内容"，建议之间必须用换行符分隔，禁止用分号连接。
   - 建议应基于影像所见和风险疾病针对性给出，不要泛泛而谈。以下为参考方向（非强制枚举，可根据实际病情灵活发挥）：
        - 进一步检查：如OCT、OCTA/FFA、视野、B超等
        - 药物治疗：如抗VEGF、糖皮质激素等
        - 激光/手术：如PRP、玻璃体切割术、PDT等
        - 营养补充：如AREDS2配方、叶黄素、控糖控压等
        - 随访周期：明确时间窗口
   - 药物/手术建议前加前提："若OCT确认...可考虑..."
   - 以"请结合临床综合判断"结尾。
"""


def report_summarizer_node(state: dict, llm: BaseChatModel) -> dict:
    image_findings = state.get("image_findings", {})
    risk_assessment = state.get("risk_assessment", {})
    detection_data = state.get("detection_data", {})
    image_diagnosis = state.get("image_diagnosis", [])
    image_clinical_advice = state.get("image_clinical_advice", "")

    if not image_findings or not risk_assessment:
        return {"report_summary": _empty_summary()}

    positive_detection = _filter_positive(detection_data)
    prompt = _build_summarizer_prompt(
        image_findings, risk_assessment, positive_detection,
        image_diagnosis, image_clinical_advice,
    )

    try:
        response = llm.invoke([
            SystemMessage(content=SUMMARIZER_SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        text = response.content.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1])
        data = json.loads(text)
        return {"report_summary": {
            "os_findings": data.get("os_findings", ""),
            "od_findings": data.get("od_findings", ""),
            "risk_text": data.get("risk_text", ""),
            "clinical_advice": data.get("clinical_advice", ""),
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        }}
    except Exception:
        return {"report_summary": _rule_based_summary(
            image_findings, risk_assessment, detection_data,
            image_diagnosis, image_clinical_advice,
        )}


def _filter_positive(detection_data: dict) -> dict:
    result = {}
    for eye, items in detection_data.items():
        positive = {}
        for key, value in items.items():
            if isinstance(value, bool) and value:
                positive[key] = value
            elif isinstance(value, (int, float)) and value > 0:
                positive[key] = value
        if positive:
            result[eye] = positive
    return result


def _build_summarizer_prompt(
    image_findings: dict, risk_assessment: dict, positive_detection: dict,
    image_diagnosis: list[str], image_clinical_advice: str,
) -> str:
    parts = []
    for eye in image_findings:
        finding = format_finding_text(image_findings.get(eye, ""))
        ra = risk_assessment.get(eye, {})
        det = positive_detection.get(eye, {})
        parts.append(
            f"{eye}眼：\n"
            f"  影像所见：{finding}\n"
            f"  风险等级：{ra.get('risk_level', 'unknown')}（{ra.get('urgency', '')}）\n"
            f"  疑似疾病：{', '.join(ra.get('disease_suspected', [])) or '无'}\n"
            f"  阳性病灶：{json.dumps(det, ensure_ascii=False) if det else '无'}\n"
        )

    prompt = "请根据以下信息汇总眼底报告：\n\n" + "\n".join(parts)
    if image_diagnosis:
        prompt += f"\n\n**影像诊断结论：**\n{', '.join(image_diagnosis)}"
    if image_clinical_advice:
        prompt += f"\n\n**影像临床建议：**\n{image_clinical_advice}"
    return prompt


def _empty_summary() -> dict:
    return {
        "od_findings": "（无数据）",
        "os_findings": "（无数据）",
        "risk_text": "（无分析数据）",
        "clinical_advice": "（无临床建议）",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


def _rule_based_summary(
    image_findings: dict, risk_assessment: dict, detection_data: dict,
    image_diagnosis: list[str] | None = None, image_clinical_advice: str = "",
) -> dict:
    od_text = format_finding_text(image_findings.get("OD", "")) or "（无数据）"
    os_text = format_finding_text(image_findings.get("OS", "")) or "（无数据）"
    lines = []
    for eye in image_findings:
        finding = format_finding_text(image_findings.get(eye, ""))
        ra = risk_assessment.get(eye, {})
        risk_level = ra.get("risk_level", "unknown")
        urgency = ra.get("urgency", "")
        diseases = ra.get("disease_suspected", [])
        disease_str = "、".join(diseases) if diseases else "未明确"
        lines.append(f"{eye}眼：{finding}。疑似疾病：{disease_str}，风险等级{risk_level}（{urgency}）。")

    risk_text = "\n\n".join(lines)
    advice = "1. 建议结合OCT等进一步检查明确诊断\n2. 请结合临床综合判断"
    if image_diagnosis:
        risk_text += f"\n\n影像诊断结论：{', '.join(image_diagnosis)}"
    if image_clinical_advice:
        advice = image_clinical_advice + "\n" + advice

    return {
        "od_findings": od_text,
        "os_findings": os_text,
        "risk_text": risk_text,
        "clinical_advice": advice,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
