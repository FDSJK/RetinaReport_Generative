import json
from unittest.mock import patch, MagicMock


@patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
@patch("src.vision.provider.CloudVisionProvider")
def test_full_pipeline_auto_mode(mock_vision):
    """End-to-end test: auto mode with bilateral images."""
    from src.knowledge.loader import KnowledgeLoader
    from src.graph.workflow import create_report_workflow

    mock_provider = MagicMock()
    mock_provider.analyze.return_value = """OD（右眼）：后极部散在点片状出血，颞侧可见硬性渗出，黄斑水肿可疑。
OS（左眼）：视盘边界清晰，后极部未见明显异常。"""
    mock_vision.return_value = mock_provider

    detector_response = type("Resp", (), {"content": json.dumps({
        "OD": {
            "risk_level": "high",
            "urgency": "紧急",
            "disease_suspected": ["糖尿病视网膜病变"],
            "evidence_level": "A",
            "summary": "右眼高危",
            "follow_up": "1周内专科就诊",
            "referral_needed": True,
            "referral_reason": "增殖期DR"
        },
        "OS": {
            "risk_level": "low",
            "urgency": "常规",
            "disease_suspected": [],
            "evidence_level": "B",
            "summary": "左眼未见异常",
            "follow_up": "1年定期复查",
            "referral_needed": False,
            "referral_reason": ""
        }
    }, ensure_ascii=False)})()

    llm_instance = MagicMock()
    llm_instance.invoke.return_value = detector_response
    risk_llm = MagicMock()
    risk_llm.bind_tools.return_value = llm_instance
    risk_agent = MagicMock()
    od_content = json.dumps({
        "risk_level": "high",
        "urgency": "紧急",
        "disease_suspected": ["糖尿病视网膜病变"],
        "evidence_level": "A",
        "summary": "右眼高危",
        "follow_up": "1周内专科就诊",
        "referral_needed": True,
        "referral_reason": "增殖期DR"
    }, ensure_ascii=False)
    os_content = json.dumps({
        "risk_level": "low",
        "urgency": "常规",
        "disease_suspected": [],
        "evidence_level": "B",
        "summary": "左眼未见异常",
        "follow_up": "1年定期复查",
        "referral_needed": False,
        "referral_reason": ""
    }, ensure_ascii=False)
    risk_agent.invoke.side_effect = [
        {"messages": [type("Resp", (), {"content": od_content})()]},
        {"messages": [type("Resp", (), {"content": os_content})()]},
    ]

    loader = KnowledgeLoader()
    vision_provider = mock_vision()

    workflow = create_report_workflow(loader, vision_provider, risk_agent, risk_llm)
    graph = workflow.compile()

    initial_state = {
        "report_id": "RPT-TEST-001",
        "image_paths": {"OD": "/fake/od.jpg", "OS": "/fake/os.jpg"},
        "detection_data": {
            "OD": {"hemorrhage_count": 15, "hard_exudate_count": 8},
            "OS": {}
        },
        "mode": "auto",
        "output_path": "/tmp/test_report.pdf",
        "patient_info": {
            "name": "测试患者",
            "age": 58,
            "gender": "男",
            "exam_date": "2026-06-01"
        },
        "image_findings": {},
        "lesion_comparison": {},
        "risk_assessment": {},
        "report_summary": {},
        "generated_report": "",
        "report_approved": False,
        "pdf_path": "",
    }

    result = graph.invoke(initial_state)

    assert result["report_approved"] is True
    assert "超广角眼底影像检查报告" in result["generated_report"]
    assert "RPT-TEST-001" not in result["generated_report"]
    assert "测试患者" in result["generated_report"]
    assert result["image_findings"]["OD"]
    assert result["image_findings"]["OS"]
    assert result["lesion_comparison"]["OD"]
    assert result["lesion_comparison"]["OS"]
    assert result["risk_assessment"]["OD"]["risk_level"] == "high"
    assert result["risk_assessment"]["OS"]["risk_level"] == "low"


@patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
@patch("src.vision.provider.CloudVisionProvider")
def test_full_pipeline_review_mode_reject(mock_vision):
    """End-to-end test: review mode with user rejection."""
    from src.knowledge.loader import KnowledgeLoader
    from src.graph.workflow import create_report_workflow

    mock_provider = MagicMock()
    mock_provider.analyze.return_value = "OD（右眼）：未见明显异常。"
    mock_vision.return_value = mock_provider

    detector_response = type("Resp", (), {"content": json.dumps({
        "OD": {
            "risk_level": "low",
            "urgency": "常规",
            "disease_suspected": [],
            "evidence_level": "B",
            "summary": "未见异常",
            "follow_up": "1年复查",
            "referral_needed": False,
            "referral_reason": ""
        }
    }, ensure_ascii=False)})()

    llm_instance = MagicMock()
    llm_instance.invoke.return_value = detector_response
    risk_llm = MagicMock()
    risk_llm.bind_tools.return_value = llm_instance
    risk_agent = MagicMock()
    od_content = json.dumps({
        "risk_level": "low",
        "urgency": "常规",
        "disease_suspected": [],
        "evidence_level": "B",
        "summary": "未见异常",
        "follow_up": "1年复查",
        "referral_needed": False,
        "referral_reason": ""
    }, ensure_ascii=False)
    risk_agent.invoke.side_effect = [
        {"messages": [type("Resp", (), {"content": od_content})()]},
    ]

    loader = KnowledgeLoader()
    vision_provider = mock_vision()

    workflow = create_report_workflow(loader, vision_provider, risk_agent, risk_llm)
    graph = workflow.compile()

    initial_state = {
        "report_id": "RPT-TEST-002",
        "image_paths": {"OD": "/fake/od.jpg"},
        "detection_data": {"OD": {}},
        "mode": "review",
        "output_path": "/tmp/review_test.pdf",
        "patient_info": {},
        "image_findings": {},
        "lesion_comparison": {},
        "risk_assessment": {},
        "report_summary": {},
        "generated_report": "",
        "report_approved": False,
        "pdf_path": "",
    }

    with patch("builtins.input", return_value="n"):
        result = graph.invoke(initial_state)

    assert result["report_approved"] is False
    assert "pdf_path" not in result or not result.get("pdf_path")


@patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"})
@patch("src.vision.provider.CloudVisionProvider")
def test_full_pipeline_no_detection_data(mock_vision):
    """End-to-end test: images without detection JSON."""
    from src.knowledge.loader import KnowledgeLoader
    from src.graph.workflow import create_report_workflow

    mock_provider = MagicMock()
    mock_provider.analyze.return_value = "OD（右眼）：后极部未见明显异常。"
    mock_vision.return_value = mock_provider

    detector_response = type("Resp", (), {"content": json.dumps({
        "OD": {
            "risk_level": "low",
            "urgency": "常规",
            "disease_suspected": [],
            "evidence_level": "B",
            "summary": "正常",
            "follow_up": "1年复查",
            "referral_needed": False,
            "referral_reason": ""
        }
    }, ensure_ascii=False)})()

    llm_instance = MagicMock()
    llm_instance.invoke.return_value = detector_response
    risk_llm = MagicMock()
    risk_llm.bind_tools.return_value = llm_instance
    risk_agent = MagicMock()
    od_content = json.dumps({
        "risk_level": "low",
        "urgency": "常规",
        "disease_suspected": [],
        "evidence_level": "B",
        "summary": "正常",
        "follow_up": "1年复查",
        "referral_needed": False,
        "referral_reason": ""
    }, ensure_ascii=False)
    risk_agent.invoke.side_effect = [
        {"messages": [type("Resp", (), {"content": od_content})()]},
    ]

    loader = KnowledgeLoader()
    vision_provider = mock_vision()

    workflow = create_report_workflow(loader, vision_provider, risk_agent, risk_llm)
    graph = workflow.compile()

    initial_state = {
        "report_id": "RPT-TEST-003",
        "image_paths": {"OD": "/fake/od.jpg"},
        "detection_data": {},
        "mode": "auto",
        "output_path": "/tmp/no_detect.pdf",
        "patient_info": {},
        "image_findings": {},
        "lesion_comparison": {},
        "risk_assessment": {},
        "report_summary": {},
        "generated_report": "",
        "report_approved": False,
        "pdf_path": "",
    }

    result = graph.invoke(initial_state)

    assert result["report_approved"] is True
    report = result["generated_report"]
    assert "<table>" in report
    assert "超广角眼底影像检查报告" in report
