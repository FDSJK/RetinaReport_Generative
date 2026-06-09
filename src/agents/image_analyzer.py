import os
from pydantic import BaseModel, Field
from src.vision.provider import VisionModelProvider


# class EyeSection(BaseModel):
#     region_findings: str = Field(description="后极部、中周部及周边部所见，客观描述各区域病灶，若无异常则写'未见明显异常'")
#     macula: str = Field(description="黄斑区状态：有无出血/水肿/渗出/前膜/裂孔等")
#     optic_disc: str = Field(description="视盘状态：颜色、边界、杯盘比形态、有无水肿或萎缩等")
#     vessels: str = Field(description="血管状态：动静脉管径、走行、有无迂曲/扩张/白线/新生血管等")

class EyeSection(BaseModel):
    region_findings: str = Field(description="后极部、中周部及周边部所见，客观描述各区域病灶，若无异常则写'未见明显异常'")
    macula: str = Field(description="黄斑区状态")
    optic_disc: str = Field(description="视盘状态")
    vessels: str = Field(description="血管状态")


class ImageAnalysisResult(BaseModel):
    image_quality: str = Field(description="图像质量评估，如清晰度、伪影、镜头污点、曝光、睫毛/镜头遮挡等")
    OD: EyeSection | None = Field(default=None, description="右眼分析，单眼图像时另一眼为null")
    OS: EyeSection | None = Field(default=None, description="左眼分析，单眼图像时另一眼为null")
    diagnosis: list[str] = Field(description="基于影像所见客观体征的诊断结论列表，1-3个")
    clinical_advice: str = Field(description="结合诊断结论的复查、进一步检查或治疗建议")


def format_finding_text(finding) -> str:
    if isinstance(finding, str):
        return finding
    lines = []
    for label, key in [
        ("后极部及周边", "region_findings"),
        ("黄斑", "macula"),
        ("视盘", "optic_disc"),
        ("血管", "vessels"),
    ]:
        val = finding.get(key, "")
        if val:
            lines.append(f"{label}：{val}" if "：" not in val else val)
    return "\n".join(lines) if lines else str(finding)


def load_prompt_from_md(file_path: str) -> str:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"提示词文件未找到: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


IMAGE_ANALYSIS_PROMPT = """

# Role
资深眼科影像诊断医师（专精超广角眼底图像）

# Profile
你拥有20年以上眼科影像诊断经验，具备精准的病灶识别能力，遵循“客观描述、严谨推断”原则，仅基于图像可见体征进行描述，不做定量判断。

# Goal
对输入的超广角（UWF）眼底图像进行专业定性分析，严格按照下方输出格式给出 JSON 结构的结果。

# Workflow (内部思考顺序)
1. 图像质控：评估清晰度、伪影、曝光、睫毛/镜片遮挡。若质量影响诊断，先行说明。
2. 眼别识别：确定是单眼还是双眼（若仅提供单眼，另一眼标记为未提供）。
3. 区域化阅片：按后极部→中周部→周边部，以及黄斑→视盘→血管→周边视网膜的顺序扫描。
4. 病灶描述：对每种可见异常，使用标准术语描述其形态、颜色、分布、边界等定性特征。
5. 阴性记录：对上述区域或病灶类型若未见异常，明确写“未见明显异常”。

# Constraints (核心红线，不可违反)
- **严禁任何定量表述**：不得出现数字（如“3处”）、尺寸（如“2mm”）、面积占比（如“1/4象限”）、数量词（如“多个”、“少量”）。允许使用“散在”、“弥漫”、“局灶”、“片状”等定性分布词。
- **严禁脑补**：仅描述图像中真实可见的体征，禁止推测未显示的病变（如“可能伴有黄斑水肿”）。
- **描述与诊断分离**：影像描述中只写体征（如“点状出血、棉絮斑”），诊断结论中才给出综合判断（如“符合非增殖期糖尿病视网膜病变”）。
- **不确定时明确标注**：对难以定性的病灶，使用“可疑”、“不除外”并说明原因（如“可疑视网膜新生血管，边界欠清”）。
- **单眼不推测对侧**：若仅提供单眼图像，输出中另一眼所有字段值为 `"not provided"`。

# 术语示例（供参考，不必机械套用）
- 出血：点状、片状、火焰状、视网膜内/下、玻璃体积血
- 渗出：棉絮状软性渗出、黄白色边界清晰硬性渗出、环形渗出
- 新生血管：视盘新生血管、视网膜新生血管、视网膜内微血管异常
- 萎缩：地图状萎缩、弥漫性色素上皮萎缩
- 周边变性：格子样变性、霜样变性、铺路石样变性
- 其他：有髓神经纤维、黄斑前膜、视网膜青灰色隆起、脉络膜缺损

# 异常处理
- 若图像无法识别为眼底图：输出 `{"error": "Not a fundus image"}` 并提示用户。
- 若图像质量严重不足：在 `image_quality` 中说明，并在各发现字段中标注“图像模糊，此区域无法评估”。

# 注意
- 严格按照 JSON 格式输出，不要添加额外解释。
- 单眼图像时，未提供的那一眼所有字段值均为 `"not provided"`（字符串）。"""


def image_analyzer_node(state: dict, vision_provider: VisionModelProvider) -> dict:
    image_paths = state["image_paths"]
    paths = [p for p in image_paths.values() if p]
    eye_order = [k for k, v in image_paths.items() if v]
    user_prompt = "请分析下面的眼底图像："

    try:
        result = vision_provider.analyze(
            paths, IMAGE_ANALYSIS_PROMPT, user_prompt,
            response_format=ImageAnalysisResult,
        )
        return _process_structured_result(result, eye_order)
    except Exception:
        return _fallback_text_parse(vision_provider, paths, eye_order)


def _process_structured_result(result: ImageAnalysisResult, eye_order: list[str]) -> dict:
    findings = {}
    for eye in eye_order:
        section = getattr(result, eye, None)
        if section is not None:
            findings[eye] = {
                "region_findings": section.region_findings,
                "macula": section.macula,
                "optic_disc": section.optic_disc,
                "vessels": section.vessels,
            }
    return {
        "image_findings": findings,
        "image_diagnosis": result.diagnosis,
        "image_clinical_advice": result.clinical_advice,
    }


def _fallback_text_parse(provider, paths: list[str], eye_order: list[str]) -> dict:
    response = provider.analyze(paths, IMAGE_ANALYSIS_PROMPT, "请分析下面的眼底图像：")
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
