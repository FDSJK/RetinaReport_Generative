import os
import yaml
from dataclasses import dataclass, field


@dataclass
class DiseaseEntry:
    disease: str
    disease_en: str
    category: str
    risk_factors: list[str] = field(default_factory=list)
    imaging_findings: list[str] = field(default_factory=list)
    lesion_triggers: dict = field(default_factory=dict)
    differential: list[str] = field(default_factory=list)
    severity_grading: dict = field(default_factory=dict)
    recommendations: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict) -> "DiseaseEntry":
        return cls(
            disease=data["disease"],
            disease_en=data.get("disease_en", ""),
            category=data.get("category", ""),
            risk_factors=data.get("risk_factors", []),
            imaging_findings=data.get("imaging_findings", []),
            lesion_triggers=data.get("lesion_triggers", {}),
            differential=data.get("differential", []),
            severity_grading=data.get("severity_grading", {}),
            recommendations=data.get("recommendations", []),
        )


class KnowledgeLoader:
    def __init__(self, knowledge_dir: str | None = None):
        if knowledge_dir is None:
            knowledge_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                "knowledge"
            )
        self._dir = knowledge_dir
        self._diseases_cache: list[DiseaseEntry] | None = None
        self._rules_cache: dict | None = None

    def load_diseases(self) -> list[DiseaseEntry]:
        if self._diseases_cache is not None:
            return self._diseases_cache
        diseases = []
        disease_dir = os.path.join(self._dir, "diseases")
        if os.path.isdir(disease_dir):
            for fname in sorted(os.listdir(disease_dir)):
                if fname.endswith((".yaml", ".yml")):
                    with open(os.path.join(disease_dir, fname), "r", encoding="utf-8") as f:
                        data = yaml.safe_load(f)
                        if data:
                            diseases.append(DiseaseEntry.from_dict(data))
        self._diseases_cache = diseases
        return diseases

    def load_uncertainty_rules(self) -> dict:
        if self._rules_cache is not None:
            return self._rules_cache
        path = os.path.join(self._dir, "uncertainty_rules.yaml")
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                self._rules_cache = yaml.safe_load(f) or {}
        else:
            self._rules_cache = {}
        return self._rules_cache

    def search_diseases(self, detection_data: dict) -> list[DiseaseEntry]:
        diseases = self.load_diseases()
        matched = []
        for disease in diseases:
            for trigger_key, trigger_def in disease.lesion_triggers.items():
                if trigger_key in detection_data:
                    value = detection_data[trigger_key]
                    if isinstance(value, bool):
                        if value:
                            matched.append(disease)
                            break
                    elif isinstance(value, (int, float)):
                        threshold = trigger_def.get("threshold", 0)
                        if value >= threshold:
                            matched.append(disease)
                            break
        return matched
