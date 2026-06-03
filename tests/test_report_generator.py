from src.agents.report_generator import report_generator_node, REPORT_TEMPLATE


def test_report_generator_generates_complete_report():
    state = {
        "report_id": "RPT-2026-001",
        "patient_info": {
            "name": "张三",
            "age": 58,
            "gender": "男",
            "exam_date": "2026-06-01"
        },
        "image_findings": {
            "OD": "后极部散在点片状出血，颞侧可见硬性渗出，黄斑水肿。",
            "OS": "视盘边界清晰，后极部未见明显异常。"
        },
        "detection_data": {
            "OD": {"hemorrhage_count": 15, "hard_exudate_count": 8},
            "OS": {}
        },
        "lesion_comparison": {
            "OD": {
                "agreements": [
                    {"lesion": "出血灶", "status": "一致"},
                    {"lesion": "渗出灶", "status": "一致"}
                ],
                "divergences": []
            },
            "OS": {
                "agreements": [],
                "divergences": []
            }
        },
        "risk_assessment": {
            "OD": {
                "risk_level": "high",
                "urgency": "紧急",
                "disease_suspected": ["糖尿病视网膜病变"],
                "evidence_level": "A",
                "summary": "右眼高危需紧急转诊",
                "follow_up": "1周内专科就诊",
                "referral_needed": True,
                "referral_reason": "增殖期DR"
            },
            "OS": {
                "risk_level": "low",
                "urgency": "常规",
                "disease_suspected": [],
                "evidence_level": "B",
                "summary": "左眼未见明显异常",
                "follow_up": "1年定期复查",
                "referral_needed": False,
                "referral_reason": ""
            }
        }
    }

    report = report_generator_node(state)

    assert "generated_report" in report
    md = report["generated_report"]
    assert "# 超广角眼底影像检查报告" in md
    assert "张三" in md
    assert "RPT-2026-001" in md
    assert "糖尿病视网膜病变" in md
    assert "OD" in md or "右眼" in md
    assert "OS" in md or "左眼" in md
    assert "后极部散在点片状出血" in md
    assert "风险分级" in md or "risk" in md.lower()
    assert "随访建议" in md or "follow_up" in md.lower()


def test_report_generator_minimal_state():
    state = {
        "report_id": "RPT-2026-002",
        "patient_info": {"name": "", "age": 0, "gender": "", "exam_date": ""},
        "image_findings": {},
        "detection_data": {},
        "lesion_comparison": {},
        "risk_assessment": {}
    }
    report = report_generator_node(state)
    md = report["generated_report"]
    assert "# 超广角眼底影像检查报告" in md
    assert "RPT-2026-002" in md
    assert len(md) > 100  # headers and structure still generated


def test_report_generator_has_proper_sections():
    state = {
        "report_id": "TEST-001",
        "patient_info": {"name": "李四", "age": 65, "gender": "女", "exam_date": "2026-06-01"},
        "image_findings": {"OD": "正常"},
        "detection_data": {"OD": {}},
        "lesion_comparison": {"OD": {"agreements": [], "divergences": []}},
        "risk_assessment": {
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
        }
    }
    report = report_generator_node(state)
    md = report["generated_report"]
    sections = ["基本信息", "检查日期", "影像所见", "检测数据", "风险分级", "随访建议"]
    for section in sections:
        assert section in md, f"Missing section: {section}"
