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


def lesion_comparator_node(state: dict) -> dict:
    image_findings = state.get("image_findings", {})
    detection_data = state.get("detection_data", {})

    comparison = {}
    for eye, description in image_findings.items():
        eye_detection = detection_data.get(eye, {})
        comparison[eye] = _compare_single_eye(description, eye_detection)

    return {"lesion_comparison": comparison}


def _keyword_present_without_negation(keyword: str, text: str) -> bool:
    idx = text.find(keyword)
    if idx == -1:
        return False
    preceding = text[max(0, idx - 8):idx]
    for neg in NEGATION_PATTERNS:
        if neg in preceding:
            return False
    return True


def _compare_single_eye(description: str, detection: dict) -> dict:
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
