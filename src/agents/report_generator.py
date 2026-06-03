REPORT_TEMPLATE = """# 超广角眼底影像检查报告

**报告编号：** {report_id}
**报告生成时间：** {generated_at}

---

## 一、基本信息

| 项目 | 内容 |
|------|------|
| 姓名 | {patient_name} |
| 年龄 | {patient_age} |
| 性别 | {patient_gender} |
| 检查日期 | {exam_date} |

---

## 二、影像所见

### 右眼（OD）

{od_findings}

### 左眼（OS）

{os_findings}

---

## 三、检测数据

### 右眼（OD）

{od_detection}

### 左眼（OS）

{os_detection}

---

## 四、模型-检测对比分析

### 右眼（OD）

{od_comparison}

### 左眼（OS）

{os_comparison}

---

## 五、风险分级与临床评估

{risk_assessment_section}

---

## 六、转诊建议

{referral_section}

---

## 报告医师签名

_____________________

**审核医师：** _______________

**报告日期：** `{sign_date}`

---

> **免责声明：** 本报告为AI辅助生成，仅供临床参考，不能替代专业医师诊断。最终诊断和治疗方案须由执业医师根据完整临床资料确定。
"""


def report_generator_node(state: dict) -> dict:
    from datetime import datetime

    report_id = state.get("report_id", "UNKNOWN")
    patient = state.get("patient_info", {})
    image_findings = state.get("image_findings", {})
    detection_data = state.get("detection_data", {})
    lesion_comparison = state.get("lesion_comparison", {})
    risk_assessment = state.get("risk_assessment", {})

    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    od_findings = _format_eye_section(image_findings, "OD")
    os_findings = _format_eye_section(image_findings, "OS")
    od_detection = _format_detection_section(detection_data, "OD")
    os_detection = _format_detection_section(detection_data, "OS")
    od_comparison = _format_comparison_section(lesion_comparison, "OD")
    os_comparison = _format_comparison_section(lesion_comparison, "OS")
    risk_section = _format_risk_section(risk_assessment)
    referral_section = _format_referral_section(risk_assessment)

    report = REPORT_TEMPLATE.format(
        report_id=report_id,
        generated_at=now,
        patient_name=patient.get("name", "") or "___________",
        patient_age=patient.get("age", "") or "___________",
        patient_gender=patient.get("gender", "") or "___________",
        exam_date=patient.get("exam_date", "") or "___________",
        od_findings=od_findings,
        os_findings=os_findings,
        od_detection=od_detection,
        os_detection=os_detection,
        od_comparison=od_comparison,
        os_comparison=os_comparison,
        risk_assessment_section=risk_section,
        referral_section=referral_section,
        sign_date=now.split(" ")[0],
    )

    return {"generated_report": report}


def _format_eye_section(findings: dict, eye: str) -> str:
    desc = findings.get(eye, "")
    if desc:
        return desc
    return "（无数据）"


def _format_detection_section(detection: dict, eye: str) -> str:
    data = detection.get(eye, {})
    if not data:
        return "（无数据）"

    label_map = {
        "hemorrhage_count": "出血灶数量",
        "hard_exudate_count": "硬性渗出数量",
        "microaneurysm_count": "微动脉瘤数量",
        "cotton_wool_spot_count": "棉绒斑数量",
        "neovascularization_present": "新生血管存在",
        "drusen_count": "玻璃膜疣数量",
        "macular_edema": "黄斑水肿",
        "subretinal_fluid": "视网膜下液",
        "atrophy": "萎缩",
        "pigment_change": "色素改变",
        "retinal_tear": "视网膜裂孔",
        "vitreous_hemorrhage": "玻璃体积血",
        "traction_detachment": "牵拉性脱离",
        "vein_occlusion_index": "静脉阻塞指数",
    }

    lines = []
    for key, value in data.items():
        label = label_map.get(key, key)
        if isinstance(value, bool):
            lines.append(f"- **{label}：** {'有' if value else '无'}")
        elif isinstance(value, float):
            lines.append(f"- **{label}：** {value:.1f}")
        else:
            lines.append(f"- **{label}：** {value}")
    return "\n".join(lines)


def _format_comparison_section(comparison: dict, eye: str) -> str:
    eye_comp = comparison.get(eye, {})
    agreements = eye_comp.get("agreements", [])
    divergences = eye_comp.get("divergences", [])

    if not agreements and not divergences:
        return "（无对比数据）"

    lines = []

    if agreements:
        lines.append("**一致性发现：**")
        for a in agreements[:5]:
            lines.append(f"- {a.get('lesion', '')}：{a.get('status', '')}")

    if divergences:
        if lines:
            lines.append("")
        lines.append("**⚠️ 定性分歧项：**")
        for d in divergences[:5]:
            lines.append(f"- {d.get('description', '')}（{d.get('terminology', '')}）")

    return "\n".join(lines)


def _format_risk_section(risk_assessment: dict) -> str:
    if not risk_assessment:
        return "（无风险评估数据）"

    lines = []

    for eye_label, eye_key in [("右眼 (OD)", "OD"), ("左眼 (OS)", "OS")]:
        ra = risk_assessment.get(eye_key)
        if not ra:
            continue

        risk_level = ra.get("risk_level", "unknown")
        urgency = ra.get("urgency", "")
        suspected = ra.get("disease_suspected", [])
        evidence = ra.get("evidence_level", "")
        summary = ra.get("summary", "")

        risk_emoji = {"low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"}.get(risk_level, "⚪")

        lines.append(f"### {eye_label}")
        lines.append(f"- **风险等级：** {risk_emoji} {risk_level.upper()}（{urgency}）")
        if suspected:
            lines.append(f"- **疑似疾病：** {', '.join(suspected)}")
        lines.append(f"- **证据等级：** {evidence}")
        lines.append(f"- **小结：** {summary}")
        lines.append(f"- **随访建议：** {ra.get('follow_up', '')}")
        lines.append("")

    return "\n".join(lines)


def _format_referral_section(risk_assessment: dict) -> str:
    referrals = []
    for eye_label, eye_key in [("右眼 (OD)", "OD"), ("左眼 (OS)", "OS")]:
        ra = risk_assessment.get(eye_key, {})
        if ra.get("referral_needed"):
            referrals.append(f"- **{eye_label}：** {ra.get('referral_reason', '风险较高')}")

    if referrals:
        return "**⚠️ 建议转诊：**\n\n" + "\n".join(referrals)
    return "无需紧急转诊。"
