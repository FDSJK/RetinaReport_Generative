import os
import re
from datetime import datetime
from src.utils.image_utils import compress_image


REPORT_TEMPLATE = """# 超广角眼底影像检查报告

{patient_info}

<table>
  <tr>
    <td style="text-align:center"><strong>左眼图像</strong><br>{os_image}</td>
    <td style="text-align:center"><strong>右眼图像</strong><br>{od_image}</td>
  </tr>
  <tr>
    <td style="text-align:center"><strong>左眼病灶标注</strong><br>{os_lesion_image}</td>
    <td style="text-align:center"><strong>右眼病灶标注</strong><br>{od_lesion_image}</td>
  </tr>
</table>

<table>
  <tr>
    <td rowspan="2" style="vertical-align:middle;width:15%"><strong>影像可见</strong></td>
    <td><strong>左眼：</strong>{os_findings}</td>
  </tr>
  <tr>
    <td><strong>右眼：</strong>{od_findings}</td>
  </tr>
  <tr>
    <td style="vertical-align:middle"><strong>风险疾病</strong></td>
    <td>{risk_text}</td>
  </tr>
  <tr>
    <td style="vertical-align:middle"><strong>临床建议</strong></td>
    <td>{clinical_advice}</td>
  </tr>
</table>

---

> **免责声明：** 本报告为AI辅助生成，仅供临床参考，不能替代专业医师诊断。最终诊断和治疗方案须由执业医师根据完整临床资料确定。

{signature_row}
"""


def report_generator_node(state: dict) -> dict:
    patient = state.get("patient_info", {})
    image_paths = state.get("image_paths", {})
    lesion_image_paths = state.get("lesion_image_paths", {})
    summary = state.get("report_summary", {})

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    output_dir = os.path.dirname(state.get("output_path", "")) or "."

    patient_info = _format_patient_info(patient)
    od_image = _format_image_tag(image_paths, "OD", output_dir)
    os_image = _format_image_tag(image_paths, "OS", output_dir)
    od_lesion_image = _format_image_tag(lesion_image_paths, "OD", output_dir)
    os_lesion_image = _format_image_tag(lesion_image_paths, "OS", output_dir)
    od_findings = summary.get("od_findings", "（无数据）")
    os_findings = summary.get("os_findings", "（无数据）")
    risk_text = summary.get("risk_text", "（无风险数据）").replace("\n", "<br>")
    clinical_advice = _format_clinical_advice(summary.get("clinical_advice", ""))
    signature_row = _format_signature(now)

    report = REPORT_TEMPLATE.format(
        patient_info=patient_info,
        od_image=od_image,
        os_image=os_image,
        od_lesion_image=od_lesion_image,
        os_lesion_image=os_lesion_image,
        od_findings=od_findings,
        os_findings=os_findings,
        risk_text=risk_text,
        clinical_advice=clinical_advice,
        signature_row=signature_row,
    )

    return {"generated_report": report}


def _format_patient_info(patient: dict) -> str:
    name = patient.get("name") or "___________"
    gender = patient.get("gender") or "___________"
    age = patient.get("age") or "___________"
    birth = patient.get("birth_date") or "___________"
    exam = patient.get("exam_date") or "___________"
    return (
        f"**姓名：** {name}　　"
        f"**性别：** {gender}　　"
        f"**年龄：** {age}　　"
        f"**出生日期：** {birth}　　"
        f"**检查时间：** {exam}"
    )


def _format_image_tag(image_paths: dict, eye: str, output_dir: str) -> str:
    path = image_paths.get(eye, "")
    if path:
        try:
            compressed = compress_image(path, output_dir)
            relative = os.path.basename(compressed)
            return f'<img src="{relative}" alt="{eye}眼图像" width="300">'
        except Exception:
            return f'<img src="{path}" alt="{eye}眼图像" width="300">'
    return f"*（{eye}眼图像未提供）*"


def _format_clinical_advice(text: str) -> str:
    if not text:
        return "（无临床建议）"
    if "\n" in text:
        return text.replace("\n", "<br>")
    if re.search(r'\d+\.\s', text):
        parts = re.split(r'(\d+\.\s)', text)
        result = parts[0] if parts and parts[0].strip() else ""
        for i in range(1, len(parts), 2):
            num = parts[i]
            body = parts[i + 1].strip() if i + 1 < len(parts) else ""
            sep = "<br>" if result else ""
            result += f"{sep}{num}{body}"
        return result
    if re.search(r'\d+\.', text):
        text = re.sub(r'[；;]\s*', '\n', text)
        text = re.sub(r'(\d+\.)', r'\n\1', text)
        return text.strip().replace("\n", "<br>")
    return text


def _format_signature(now: str) -> str:
    return (
        f"**报告医师：** _______________　　"
        f"**审核医师：** _______________\n\n"
        f"**报告日期：** `{now.split(' ')[0]}`"
    )
