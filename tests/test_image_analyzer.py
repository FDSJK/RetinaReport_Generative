from unittest.mock import patch, MagicMock
from src.agents.image_analyzer import image_analyzer_node


def test_image_analyzer_returns_qualitative_descriptions():
    mock_provider = MagicMock()
    mock_provider.analyze.return_value = """OD（右眼）：后极部散在点片状出血，颞侧可见硬性渗出。
OS（左眼）：黄斑区局限性浆液性脱离样改变。"""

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
    assert isinstance(findings["OD"], str)
    assert len(findings["OD"]) > 0
    mock_provider.analyze.assert_called_once()


def test_image_analyzer_single_eye():
    mock_provider = MagicMock()
    mock_provider.analyze.return_value = "OD（右眼）：后极部可见散在出血灶。"
    state = {"image_paths": {"OD": "/fake/od.jpg"}, "detection_data": {}}
    result = image_analyzer_node(state, mock_provider)
    assert "OD" in result["image_findings"]
    assert "OS" not in result["image_findings"]
