from unittest.mock import patch, MagicMock
from src.agents.image_analyzer import image_analyzer_node, ImageAnalysisResult, EyeSection


def test_image_analyzer_returns_qualitative_descriptions():
    mock_result = ImageAnalysisResult(
        image_quality="图像清晰，无伪影遮挡",
        OD=EyeSection(
            region_findings="后极部散在点片状出血，颞侧可见硬性渗出。",
            macula="黄斑水肿可疑",
            optic_disc="视盘边界清晰",
            vessels="动脉走行自然",
        ),
        OS=EyeSection(
            region_findings="黄斑区局限性浆液性脱离样改变。",
            macula="未见明显异常",
            optic_disc="未见明显异常",
            vessels="未见明显异常",
        ),
        diagnosis=["糖尿病视网膜病变", "中心性浆液性脉络膜视网膜病变"],
        clinical_advice="建议行OCT检查明确诊断",
    )
    mock_provider = MagicMock()
    mock_provider.analyze.return_value = mock_result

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
    assert isinstance(findings["OD"], dict)
    assert "region_findings" in findings["OD"]
    assert len(findings["OD"]["region_findings"]) > 0
    assert result["image_diagnosis"] == ["糖尿病视网膜病变", "中心性浆液性脉络膜视网膜病变"]
    assert "OCT" in result["image_clinical_advice"]
    mock_provider.analyze.assert_called_once()


def test_image_analyzer_single_eye():
    mock_result = ImageAnalysisResult(
        image_quality="图像清晰",
        OD=EyeSection(
            region_findings="后极部可见散在出血灶。",
            macula="未见明显异常",
            optic_disc="视盘边界清晰",
            vessels="未见明显异常",
        ),
        OS=None,
        diagnosis=["糖尿病视网膜病变"],
        clinical_advice="建议定期复查",
    )
    mock_provider = MagicMock()
    mock_provider.analyze.return_value = mock_result
    state = {"image_paths": {"OD": "/fake/od.jpg"}, "detection_data": {}}
    result = image_analyzer_node(state, mock_provider)
    assert "OD" in result["image_findings"]
    assert "OS" not in result["image_findings"]
    assert result["image_diagnosis"] == ["糖尿病视网膜病变"]


def test_image_analyzer_fallback_text_parse():
    mock_provider = MagicMock()
    mock_provider.analyze.side_effect = [
        Exception("structured output not supported"),
        """OD（右眼）：后极部散在点片状出血，颞侧可见硬性渗出。
OS（左眼）：黄斑区局限性浆液性脱离样改变。""",
    ]

    state = {
        "image_paths": {"OD": "/fake/od.jpg", "OS": "/fake/os.jpg"},
        "detection_data": {},
    }

    result = image_analyzer_node(state, mock_provider)
    assert "image_findings" in result
    findings = result["image_findings"]
    assert "OD" in findings
    assert "OS" in findings
    assert isinstance(findings["OD"], str)
    assert "image_diagnosis" not in result
