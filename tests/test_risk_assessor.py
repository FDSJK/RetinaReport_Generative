import pytest
from unittest.mock import MagicMock
from src.agents.risk_assessor import risk_assessor_node, RISK_ASSESSMENT_PROMPT
from src.knowledge.loader import KnowledgeLoader


def test_risk_assessor_produces_risk_assessment():
    loader = KnowledgeLoader()
    agent = MagicMock()

    state = {
        "image_findings": {
            "OD": {
                "region_findings": "后极部散在点片状出血，颞侧硬性渗出，黄斑水肿可疑。",
                "macula": "黄斑水肿可疑",
                "optic_disc": "视盘边界清晰",
                "vessels": "动脉管径正常",
            },
            "OS": {
                "region_findings": "视盘边界清晰，后极部未见明显异常。",
                "macula": "未见明显异常",
                "optic_disc": "未见明显异常",
                "vessels": "未见明显异常",
            }
        },
        "detection_data": {
            "OD": {"hemorrhage_count": 15, "hard_exudate_count": 8},
            "OS": {"hemorrhage_count": 0}
        },
        "lesion_comparison": {
            "OD": {
                "agreements": [
                    {"lesion": "出血灶", "status": "一致"}
                ],
                "divergences": []
            },
            "OS": {
                "agreements": [],
                "divergences": []
            }
        }
    }

    result = risk_assessor_node(state, loader, agent)

    assert "risk_assessment" in result
    ra = result["risk_assessment"]
    assert "OD" in ra
    assert "OS" in ra
    for eye in ["OD", "OS"]:
        assert "risk_level" in ra[eye]
        assert "urgency" in ra[eye]
        assert "follow_up" in ra[eye]
        assert "disease_suspected" in ra[eye]


def test_risk_assessor_os_low_risk():
    loader = KnowledgeLoader()
    agent = MagicMock()
    agent.invoke.side_effect = Exception("mock")
    state = {
        "image_findings": {
            "OS": {
                "region_findings": "视盘边界清晰，后极部未见明显异常。",
                "macula": "未见明显异常",
                "optic_disc": "未见明显异常",
                "vessels": "未见明显异常",
            }
        },
        "detection_data": {"OS": {"hemorrhage_count": 0}},
        "lesion_comparison": {
            "OS": {"agreements": [], "divergences": []}
        }
    }
    result = risk_assessor_node(state, loader, agent)
    ra = result["risk_assessment"]["OS"]
    assert ra["risk_level"] == "low"
    assert ra["urgency"] == "常规"


def test_risk_assessor_with_empty_data():
    loader = KnowledgeLoader()
    agent = MagicMock()
    state = {
        "image_findings": {},
        "detection_data": {},
        "lesion_comparison": {}
    }
    result = risk_assessor_node(state, loader, agent)
    assert result == {}
