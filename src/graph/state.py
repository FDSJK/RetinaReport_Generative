from typing import TypedDict, Optional


class EyeFindings(TypedDict):
    description: str


class LesionComparison(TypedDict, total=False):
    findings: dict
    divergences: list[dict]


class DiseaseRisk(TypedDict):
    disease: str
    eye: str
    severity: str
    imaging_evidence: list[str]
    risk_factors: list[str]
    differential: list[str]


class Recommendation(TypedDict):
    content: str
    level: str
    source: str


class RiskAssessment(TypedDict):
    diseases: list[DiseaseRisk]
    recommendations: list[Recommendation]


class ReportState(TypedDict):
    image_paths: dict
    detection_data: dict
    mode: str
    check_date: Optional[str]

    image_findings: dict
    lesion_comparison: dict
    risk_assessment: RiskAssessment

    report_markdown: str
    report_pdf_path: str
