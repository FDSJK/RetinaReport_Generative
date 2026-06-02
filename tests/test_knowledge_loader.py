import os
import tempfile
from src.knowledge.loader import KnowledgeLoader, DiseaseEntry


def test_load_diseases_returns_list():
    with tempfile.TemporaryDirectory() as tmpdir:
        disease_dir = os.path.join(tmpdir, "diseases")
        os.makedirs(disease_dir)
        yaml_content = """
disease: 测试疾病
disease_en: Test Disease
category: 测试类别
risk_factors: []
imaging_findings: []
lesion_triggers: {}
differential: []
severity_grading: {}
recommendations: []
"""
        with open(os.path.join(disease_dir, "test.yaml"), "w") as f:
            f.write(yaml_content)

        loader = KnowledgeLoader(tmpdir)
        diseases = loader.load_diseases()
        assert len(diseases) >= 1
        assert diseases[0].disease == "测试疾病"


def test_load_uncertainty_rules_returns_dict():
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_content = """
model_positive_detection_negative:
  description: "test"
  terminology: "可疑"
detection_positive_model_negative:
  description: "test"
  terminology: "请结合临床"
"""
        with open(os.path.join(tmpdir, "uncertainty_rules.yaml"), "w") as f:
            f.write(yaml_content)

        loader = KnowledgeLoader(tmpdir)
        rules = loader.load_uncertainty_rules()
        assert "model_positive_detection_negative" in rules
        assert rules["model_positive_detection_negative"]["terminology"] == "可疑"


def test_search_diseases_by_triggers():
    with tempfile.TemporaryDirectory() as tmpdir:
        disease_dir = os.path.join(tmpdir, "diseases")
        os.makedirs(disease_dir)
        yaml_content = """
disease: 测试疾病
disease_en: Test
category: 测试
risk_factors: []
imaging_findings: [出血]
lesion_triggers:
  hemorrhage_count:
    threshold: 5
    description: test
differential: []
severity_grading: {}
recommendations: []
"""
        with open(os.path.join(disease_dir, "test.yaml"), "w") as f:
            f.write(yaml_content)

        loader = KnowledgeLoader(tmpdir)
        matches = loader.search_diseases({"hemorrhage_count": 10})
        assert len(matches) >= 1
