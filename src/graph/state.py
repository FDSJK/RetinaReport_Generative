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
    report_id: str
    image_paths: dict
    lesion_image_paths: dict
    detection_data: dict
    mode: str
    check_date: Optional[str]
    output_path: str
    patient_info: dict

    image_findings: dict
    lesion_comparison: dict
    
    risk_assessment: dict
    report_summary: dict

    image_diagnosis: list[str]
    image_clinical_advice: str

    generated_report: str
    report_approved: bool
    pdf_path: str
