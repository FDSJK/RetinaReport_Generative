from typing import Literal
from langgraph.graph import StateGraph, END
from langchain_core.language_models import BaseChatModel
from src.graph.state import ReportState
from src.knowledge.loader import KnowledgeLoader
from src.vision.provider import VisionModelProvider
from src.agents.image_analyzer import image_analyzer_node
from src.agents.lesion_comparator import lesion_comparator_node
from src.agents.risk_assessor import risk_assessor_node
from src.agents.report_summarizer import report_summarizer_node
from src.agents.report_generator import report_generator_node
from src.agents.review_gate import review_gate_node
from src.agents.pdf_renderer import pdf_renderer_node


DIAGNOSTIC_REPORT_DAG = {
    "image_analyzer": ["lesion_comparator"],
    "lesion_comparator": ["risk_assessor"],
    "risk_assessor": ["report_summarizer"],
    "report_summarizer": ["report_generator"],
    "report_generator": ["review_gate"],
    "review_gate": ["pdf_renderer"],
    "pdf_renderer": ["end"],
    "end": [],
}


def create_report_workflow(
    loader: KnowledgeLoader,
    vision_provider: VisionModelProvider,
    risk_agent,
    risk_llm: BaseChatModel,
) -> StateGraph:
    workflow = StateGraph(ReportState)

    def _image_analyzer(state: ReportState) -> dict:
        return image_analyzer_node(state, vision_provider)

    def _lesion_comparator(state: ReportState) -> dict:
        return lesion_comparator_node(state, risk_llm)

    def _risk_assessor(state: ReportState) -> dict:
        return risk_assessor_node(state, loader, risk_agent)

    def _report_summarizer(state: ReportState) -> dict:
        return report_summarizer_node(state, risk_llm)

    def _report_generator(state: ReportState) -> dict:
        return report_generator_node(state)

    def _review_gate(state: ReportState) -> dict:
        return review_gate_node(state)

    def _pdf_renderer(state: ReportState) -> dict:
        output_path = state.get("output_path", "report.pdf")
        return pdf_renderer_node(state, output_path)

    workflow.add_node("image_analyzer", _image_analyzer)
    workflow.add_node("lesion_comparator", _lesion_comparator)
    workflow.add_node("risk_assessor", _risk_assessor)
    workflow.add_node("report_summarizer", _report_summarizer)
    workflow.add_node("report_generator", _report_generator)
    workflow.add_node("review_gate", _review_gate)
    workflow.add_node("pdf_renderer", _pdf_renderer)

    workflow.set_entry_point("image_analyzer")
    workflow.add_edge("image_analyzer", "lesion_comparator")
    workflow.add_edge("lesion_comparator", "risk_assessor")
    workflow.add_edge("risk_assessor", "report_summarizer")
    workflow.add_edge("report_summarizer", "report_generator")
    workflow.add_edge("report_generator", "review_gate")

    def should_render_pdf(state: ReportState) -> Literal["pdf_renderer", "end"]:
        if state.get("report_approved", True):
            return "pdf_renderer"
        return "end"

    workflow.add_conditional_edges(
        "review_gate",
        should_render_pdf,
        {"pdf_renderer": "pdf_renderer", "end": END}
    )

    workflow.add_edge("pdf_renderer", END)

    return workflow
