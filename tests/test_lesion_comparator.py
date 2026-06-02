from src.agents.lesion_comparator import lesion_comparator_node


def test_lesion_comparator_no_divergence():
    state = {
        "image_findings": {"OD": "后极部散在点片状出血，颞侧硬性渗出。"},
        "detection_data": {
            "OD": {"hemorrhage_count": 15, "hard_exudate_count": 8}
        }
    }
    result = lesion_comparator_node(state)
    assert "lesion_comparison" in result
    comp = result["lesion_comparison"]
    assert "OD" in comp
    od_result = comp["OD"]
    assert "agreements" in od_result
    assert "divergences" in od_result


def test_lesion_comparator_model_finds_detection_misses():
    state = {
        "image_findings": {"OD": "黄斑区可见渗出样改变。"},
        "detection_data": {"OD": {"hard_exudate_count": 0}}
    }
    result = lesion_comparator_node(state)
    comp = result["lesion_comparison"]["OD"]
    has_model_only = any(
        "检测未见明显定量异常" in d.get("description", "")
        for d in comp["divergences"]
    )
    assert has_model_only


def test_lesion_comparator_detection_has_model_misses():
    state = {
        "image_findings": {"OD": "视盘边界清晰，后极部未见明显出血。"},
        "detection_data": {"OD": {"hemorrhage_count": 10}}
    }
    result = lesion_comparator_node(state)
    comp = result["lesion_comparison"]["OD"]
    has_detection_only = any(
        "影像分析未见明显对应改变" in d.get("description", "")
        for d in comp["divergences"]
    )
    assert has_detection_only
