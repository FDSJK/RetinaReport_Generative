import json
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from src.agents.image_analyzer import format_finding_text


NEGATION_PATTERNS = ("未见明显", "未见", "无明显", "尚未出现", "无明确", "未查见")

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



LESION_COMPARISON_PROMPT = """你是一名眼科影像分析专家。请对比分析以下信息并输出JSON结果。

分析步骤：
1. 从影像描述文本中提取所有提及的病灶名称
2. 将提取的病灶与检测阳性病灶列表进行对比
3. 输出对比结果JSON

注意：
- 需排除否定描述（如"未见出血"、"无明显渗出"、"未见明显异常"等），这类不算阳性病灶
- 同一类病灶可能有多个表述，应合并为统一的中文病灶名（如"渗出"、"渗出灶"、"渗出样改变"统一为"渗出"）
- 注意判别同一个病灶的不同表述或者简化版表述，避免重复记录（比如增殖膜，纤维增殖膜是同一种病灶）

输出JSON格式（严格JSON，无额外文字）：
{{
  "agreements": [
    {{"lesion": "病灶中文名", "model_mention": "原文提及的关键词", "detection_key": "检测字段名", "status": "一致"}}
  ],
  "divergences": [
    {{"type": "model_positive_detection_negative", "lesion": "病灶中文名", "description": "影像分析提示XX样改变，检测未见明显定量异常", "terminology": "可疑"}},
    {{"type": "detection_positive_model_negative", "lesion": "病灶中文名", "description": "检测提示XX，影像分析未见明显对应改变", "terminology": "请结合临床"}}
  ]
}}

规则：
- 文本和检测都有的病灶 → 放入 agreements
- 仅文本提及的病灶 → 放入 divergences（type: model_positive_detection_negative，terminology: "可疑"）
- 仅检测阳性的病灶 → 放入 divergences（type: detection_positive_model_negative，terminology: "请结合临床"）
- 仅输出JSON，严禁额外文字或注释

输入：
**影像描述文本：**
{description}

**检测阳性病灶列表：**
{detection_positives}
"""


def lesion_comparator_node(state: dict, llm: BaseChatModel) -> dict:
    image_findings = state.get("image_findings", {})
    detection_data = state.get("detection_data", {})

    comparison = {}
    for eye, description in image_findings.items():
        eye_detection = detection_data.get(eye, {})
        comparison[eye] = _compare_single_eye(format_finding_text(description), eye_detection, llm)

    return {"lesion_comparison": comparison}


def _compare_single_eye(description: str, detection: dict, llm: BaseChatModel) -> dict:
    try:
        return _llm_compare(description, detection, llm)
    except Exception:
        return _rule_based_compare(description, detection)


def _extract_detection_positives(detection: dict) -> dict:
    positives = []
    for key, value in detection.items():
        is_positive = False
        if isinstance(value, bool) and value:
            is_positive = True
        elif isinstance(value, (int, float)) and value > 0:
            is_positive = True
        if is_positive:
            positives.append(key)
            
    return positives


def _format_detection_positives(positives: dict) -> str:
    if not positives:
        return "（无阳性检测结果）"
    return ",".join(positives)


def _llm_compare(description: str, detection: dict, llm: BaseChatModel) -> dict:
    detection_positives = _extract_detection_positives(detection)
    detection_str = _format_detection_positives(detection_positives)

    prompt = LESION_COMPARISON_PROMPT.format(
        description=description,
        detection_positives=detection_str,
    )

    response = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content="请输出对比结果的JSON。"),
    ])

    text = response.content.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1])
        text = text.strip()

    data = json.loads(text)
    return {
        "agreements": data.get("agreements", []),
        "divergences": data.get("divergences", []),
    }


def _rule_based_compare(description: str, detection: dict) -> dict:
    description_lower = description.lower()
    agreements = []
    divergences = []

    for keyword, lesion_name in LESION_KEYWORDS.items():
        detected_in_model = _keyword_present_without_negation(
            keyword, description_lower
        )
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
                if DETECTION_KEY_MAP.get(keyword) == det_key and not _keyword_present_without_negation(
                    keyword, description_lower
                ):
                    divergences.append({
                        "type": "detection_positive_model_negative",
                        "lesion": lesion_name,
                        "description": f"检测提示存在{lesion_name}，影像分析未见明显对应改变",
                        "terminology": "请结合临床"
                    })
        elif isinstance(det_val, (int, float)) and det_val > 0:
            for keyword, lesion_name in LESION_KEYWORDS.items():
                if DETECTION_KEY_MAP.get(keyword) == det_key and not _keyword_present_without_negation(
                    keyword, description_lower
                ):
                    divergences.append({
                        "type": "detection_positive_model_negative",
                        "lesion": lesion_name,
                        "description": f"检测提示{int(det_val)}处{lesion_name}，影像分析未见明显对应改变",
                        "terminology": "请结合临床"
                    })

    return {"agreements": agreements, "divergences": divergences}


def _keyword_present_without_negation(keyword: str, text: str) -> bool:
    idx = text.find(keyword)
    if idx == -1:
        return False
    preceding = text[max(0, idx - 8):idx]
    for neg in NEGATION_PATTERNS:
        if neg in preceding:
            return False
    return True
