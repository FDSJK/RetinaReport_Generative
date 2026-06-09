from src.agents.lesion_comparator import lesion_comparator_node
from unittest.mock import MagicMock


def test_lesion_comparator_no_divergence():
    llm = MagicMock()
    state = {
        "image_findings": {
            "OD": {
                "region_findings": "后极部散在点片状出血，颞侧硬性渗出。",
                "macula": "未见明显异常",
                "optic_disc": "未见明显异常",
                "vessels": "未见明显异常",
            }
        },
        "detection_data": {
            "OD": {"hemorrhage_count": 10, "hard_exudate_count": 5}
        }
    }
    result = lesion_comparator_node(state, llm)
    assert "lesion_comparison" in result
    comp = result["lesion_comparison"]
    assert "OD" in comp
    assert "agreements" in comp["OD"]
    for agreement in comp["OD"]["agreements"]:
        assert agreement["status"] == "一致"


def test_lesion_comparator_model_finds_detection_misses():
    state = {
        "image_findings": {
            "OD": {
                "region_findings": "后极部可见散在棉绒斑样改变，周边区小片出血。",
                "macula": "未见明显异常",
                "optic_disc": "未见明显异常",
                "vessels": "未见明显异常",
            }
        },
        "detection_data": {"OD": {}}
    }
    llm = MagicMock()
    result = lesion_comparator_node(state, llm)
    comp = result["lesion_comparison"]["OD"]
    divergences = comp.get("divergences", [])
    divergence_types = [d["type"] for d in divergences]
    assert "model_positive_detection_negative" in divergence_types


def test_lesion_comparator_detection_has_model_misses():
    state = {
        "image_findings": {
            "OD": {
                "region_findings": "后极部未见明显异常。",
                "macula": "未见明显异常",
                "optic_disc": "未见明显异常",
                "vessels": "未见明显异常",
            }
        },
        "detection_data": {
            "OD": {
                "hemorrhage_count": 5,
                "microaneurysm_count": 3,
                "hard_exudate_count": 0,
            }
        }
    }
    llm = MagicMock()
    result = lesion_comparator_node(state, llm)
    comp = result["lesion_comparison"]["OD"]
    divergences = comp.get("divergences", [])
    divergence_types = [d["type"] for d in divergences]
    assert "detection_positive_model_negative" in divergence_types
