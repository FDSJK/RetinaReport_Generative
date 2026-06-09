from src.agents.report_generator import report_generator_node


def test_report_generator_generates_complete_report():
    state = {
        "patient_info": {
            "name": "张三",
            "age": 58,
            "gender": "男",
            "birth_date": "1968-03-15",
            "exam_date": "2026-06-01"
        },
        "image_paths": {},
        "report_summary": {
            "od_findings": "后极部散在点片状出血，颞侧可见硬性渗出，黄斑水肿。",
            "os_findings": "视盘边界清晰，后极部未见明显异常。",
            "risk_text": "右眼：高度疑似糖尿病视网膜病变（增殖期），风险等级HIGH。\n左眼：未见明显异常，风险等级LOW。",
            "clinical_advice": "1. 建议行OCT检查评估黄斑水肿\n2. 若OCT确认黄斑水肿，可考虑抗VEGF治疗\n3. 请结合临床综合判断"
        },
        "output_path": "output/report.pdf",
    }

    report = report_generator_node(state)

    assert "generated_report" in report
    md = report["generated_report"]
    assert "# 超广角眼底影像检查报告" in md
    assert "张三" in md
    assert "糖尿病视网膜病变" in md
    assert "后极部散在点片状出血" in md
    assert "抗VEGF" in md
    assert "<table>" in md
    assert "rowspan" in md
    assert "<strong>影像可见</strong>" in md
    assert "<strong>风险疾病</strong>" in md
    assert "<strong>临床建议</strong>" in md


def test_report_generator_minimal_state():
    state = {
        "patient_info": {},
        "image_paths": {},
        "report_summary": {},
        "output_path": "output/report.pdf",
    }
    report = report_generator_node(state)
    md = report["generated_report"]
    assert "# 超广角眼底影像检查报告" in md
    assert "<table>" in md
    assert len(md) > 100


def test_report_generator_has_proper_sections():
    state = {
        "patient_info": {"name": "李四", "age": 65, "gender": "女", "exam_date": "2026-06-01"},
        "image_paths": {},
        "report_summary": {
            "od_findings": "正常。",
            "os_findings": "未见明显异常。",
            "risk_text": "整体风险低。",
            "clinical_advice": "1. 建议定期复查"
        },
        "output_path": "output/report.pdf",
    }
    report = report_generator_node(state)
    md = report["generated_report"]
    sections = ["姓名", "影像可见", "风险疾病", "临床建议"]
    for section in sections:
        assert section in md, f"Missing section: {section}"


def test_risk_text_newlines_converted_to_br():
    state = {
        "patient_info": {},
        "image_paths": {},
        "report_summary": {
            "od_findings": "（无数据）",
            "os_findings": "（无数据）",
            "risk_text": "第一行\n第二行\n第三行",
            "clinical_advice": ""
        },
        "output_path": "output/report.pdf",
    }
    report = report_generator_node(state)
    md = report["generated_report"]
    assert "第一行<br>第二行<br>第三行" in md


def test_image_tag_without_files():
    state = {
        "patient_info": {},
        "image_paths": {"OD": "nonexistent.jpg"},
        "report_summary": {
            "od_findings": "test",
            "os_findings": "test",
            "risk_text": "",
            "clinical_advice": ""
        },
        "output_path": "output/report.pdf",
    }
    report = report_generator_node(state)
    md = report["generated_report"]
    assert "nonexistent.jpg" in md
    assert "<strong>右眼：</strong>" in md


def test_clinical_advice_smart_splitting():
    """编号无换行时应自动拆分为 <br> 行"""
    from src.agents.report_generator import _format_clinical_advice

    assert _format_clinical_advice("") == "（无临床建议）"

    result = _format_clinical_advice("1. 建议A 2. 建议B 3. 建议C")
    assert "<br>" in result
    assert result.count("<br>") >= 2

    result = _format_clinical_advice("建议A\n建议B\n建议C")
    assert "<br>" in result
    assert result.count("<br>") >= 2
