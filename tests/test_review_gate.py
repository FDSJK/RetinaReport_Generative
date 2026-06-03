from io import StringIO
from unittest.mock import patch
from src.agents.review_gate import review_gate_node


def test_review_gate_passes_auto_mode():
    state = {
        "mode": "auto",
        "generated_report": "# 报告\n内容"
    }
    result = review_gate_node(state)
    assert "report_approved" in result
    assert result["report_approved"] is True


def test_review_gate_review_mode_approve():
    state = {
        "mode": "review",
        "generated_report": "# 报告\n内容"
    }
    with patch("builtins.input", return_value="y"):
        result = review_gate_node(state)
        assert "report_approved" in result
        assert result["report_approved"] is True


def test_review_gate_review_mode_reject():
    state = {
        "mode": "review",
        "generated_report": "# 报告\n内容"
    }
    with patch("builtins.input", return_value="n"):
        result = review_gate_node(state)
        assert "report_approved" in result
        assert result["report_approved"] is False


def test_review_gate_unknown_mode_defaults_auto():
    state = {
        "mode": "unknown_mode_xyz",
        "generated_report": "# 报告\n内容"
    }
    result = review_gate_node(state)
    assert result["report_approved"] is True
