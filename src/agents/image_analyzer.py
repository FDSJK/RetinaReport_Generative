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
