import pytest
from unittest.mock import MagicMock, patch
from src.graph.workflow import create_report_workflow, DIAGNOSTIC_REPORT_DAG


def test_create_report_workflow_compiles():
    loader = MagicMock()
    vision_provider = MagicMock()
    tools = MagicMock()
    risk_agent = MagicMock()
    risk_llm = MagicMock()
    workflow = create_report_workflow(loader, vision_provider, risk_agent, risk_llm)
    assert workflow is not None
    graph = workflow.compile()
    assert graph is not None


def test_workflow_has_all_nodes():
    assert "image_analyzer" in DIAGNOSTIC_REPORT_DAG
    assert "lesion_comparator" in DIAGNOSTIC_REPORT_DAG
    assert "risk_assessor" in DIAGNOSTIC_REPORT_DAG
    assert "report_summarizer" in DIAGNOSTIC_REPORT_DAG
    assert "report_generator" in DIAGNOSTIC_REPORT_DAG
    assert "review_gate" in DIAGNOSTIC_REPORT_DAG
    assert "pdf_renderer" in DIAGNOSTIC_REPORT_DAG
    assert "end" in DIAGNOSTIC_REPORT_DAG


def test_workflow_has_correct_edges():
    nodes = DIAGNOSTIC_REPORT_DAG
    assert "lesion_comparator" in nodes.get("image_analyzer", [])
    assert "risk_assessor" in nodes.get("lesion_comparator", [])
    assert "report_summarizer" in nodes.get("risk_assessor", [])
    assert "report_generator" in nodes.get("report_summarizer", [])
    assert "review_gate" in nodes.get("report_generator", [])
    assert "pdf_renderer" in nodes.get("review_gate", [])


def test_add_conditional_edges():
    has_conditional_edges = False
    if "review_gate" in DIAGNOSTIC_REPORT_DAG:
        edge = DIAGNOSTIC_REPORT_DAG["review_gate"]
        conditional_start = "pdf_renderer" if "pdf_renderer" in edge else None
        if conditional_start:
            has_conditional_edges = True
    assert has_conditional_edges
