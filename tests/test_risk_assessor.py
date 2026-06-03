import pytest
from src.agents.risk_assessor import risk_assessor_node, RISK_ASSESSMENT_PROMPT
from src.knowledge.tools import create_knowledge_tools
from src.knowledge.loader import KnowledgeLoader


def test_risk_assessor_produces_risk_assessment():
    loader = KnowledgeLoader()
    tools = create_knowledge_tools(loader)

    state = {
        "image_findings": {
            "OD": "后极部散在点片状出血，颞侧硬性渗出，黄斑水肿可疑。",
            "OS": "视盘边界清晰，后极部未见明显异常。"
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

    result = risk_assessor_node(state, tools, loader)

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
    tools = create_knowledge_tools(loader)
    state = {
        "image_findings": {"OS": "视盘边界清晰，后极部未见明显异常。"},
        "detection_data": {"OS": {"hemorrhage_count": 0}},
        "lesion_comparison": {
            "OS": {"agreements": [], "divergences": []}
        }
    }
    result = risk_assessor_node(state, tools, loader)
    ra = result["risk_assessment"]["OS"]
    assert ra["risk_level"] == "low"
    assert ra["urgency"] == "常规"


def test_risk_assessor_with_empty_data():
    loader = KnowledgeLoader()
    tools = create_knowledge_tools(loader)
    state = {
        "image_findings": {},
        "detection_data": {},
        "lesion_comparison": {}
    }
    result = risk_assessor_node(state, tools, loader)
    assert result == {}
