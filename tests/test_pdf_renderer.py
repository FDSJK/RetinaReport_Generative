import os
import tempfile
import pytest
from src.agents.pdf_renderer import pdf_renderer_node


def test_pdf_renderer_creates_pdf():
    state = {
        "generated_report": """# 测试报告

这是一份测试报告。
"""
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = os.path.join(tmpdir, "test_report.pdf")
        result = pdf_renderer_node(state, output_path=pdf_path)
        assert "pdf_path" in result
        assert result["pdf_path"] == pdf_path
        if "renderer_fallback" in result:
            pytest.skip("WeasyPrint not available")
        assert os.path.exists(pdf_path)
        assert os.path.getsize(pdf_path) > 0


def test_pdf_renderer_no_report():
    state = {"generated_report": None}
    result = pdf_renderer_node(state, output_path="/nonexistent/report.pdf")
    assert result == {}
