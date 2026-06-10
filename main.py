#!/usr/bin/env python3
"""UWF Fundus Report Generation System — CLI Entry Point.

Usage:
    python main.py --od path/to/od.jpg --os path/to/os.jpg --detection path/to/detection.json

Modes:
    auto    - Fully automated report generation
    review  - Interactive review before finalization
"""

import argparse
import sys
import json
import os

from src.utils.config import load_config
from src.vision.provider import create_vision_provider
from src.agents.risk_assessor import create_risk_llm, create_risk_agent
from src.knowledge.loader import KnowledgeLoader
from src.knowledge.tools import create_knowledge_tools, load_mcp_tools
from src.graph.workflow import create_report_workflow


def parse_args(input_args: list = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UWF 超广角眼底影像报告生成系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
    python main.py --od images/od.jpg --os images/os.jpg --detection data/detection.json
    python main.py --od images/od.jpg --mode auto
    python main.py --od images/od.jpg --os images/os.jpg --detection data/detection.json --mode review --output my_report.pdf
        """,
    )
    parser.add_argument(
        "--od", type=str, default=None,
        help="右眼 UWF 图像路径"
    )
    parser.add_argument(
        "--os", type=str, default=None,
        help="左眼 UWF 图像路径"
    )
    parser.add_argument(
        "--od-lesion", type=str, default=None,
        help="右眼病灶标注图像路径"
    )
    parser.add_argument(
        "--os-lesion", type=str, default=None,
        help="左眼病灶标注图像路径"
    )
    parser.add_argument(
        "--detection", type=str, default=None,
        help="JSON 病灶检测结果路径"
    )
    parser.add_argument(
        "--mode", type=str, default="auto",
        choices=["auto", "review"],
        help="运行模式: auto 全自动, review 人工审核 (默认: auto)"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="配置文件路径 (默认: config.yaml)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="输出 PDF 路径 (默认: report_YYYYMMDD_HHMMSS.pdf)"
    )
    return parser.parse_args(input_args)


def validate_args(args: argparse.Namespace) -> tuple:
    if args.mode not in ("auto", "review"):
        return False, f"不支持的模式: {args.mode}，可用模式: auto, review"

    if not args.od and not args.os:
        return False, "至少需要提供一只眼睛的图像 (--od 或 --os)"

    if args.od and not os.path.exists(args.od):
        return False, f"右眼图像文件不存在: {args.od}"

    if args.os and not os.path.exists(args.os):
        return False, f"左眼图像文件不存在: {args.os}"

    if getattr(args, "od_lesion", None) and not os.path.exists(args.od_lesion):
        return False, f"右眼病灶标注图像文件不存在: {args.od_lesion}"

    if getattr(args, "os_lesion", None) and not os.path.exists(args.os_lesion):
        return False, f"左眼病灶标注图像文件不存在: {args.os_lesion}"

    if args.detection and not os.path.exists(args.detection):
        return False, f"检测数据文件不存在: {args.detection}"

    if args.output:
        output_dir = os.path.dirname(args.output) or "."
        if not os.path.exists(output_dir):
            return False, f"输出目录不存在: {output_dir}"

    return True, ""


def _generate_output_path() -> str:
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"report_{timestamp}.pdf"


def _generate_report_id() -> str:
    from datetime import datetime
    from uuid import uuid4
    timestamp = datetime.now().strftime("%Y%m%d")
    unique = str(uuid4())[:8].upper()
    return f"RPT-{timestamp}-{unique}"


def main():
    input_args = [
        "--od", "images/16438564-OD.jpg",
        "--os", "images/16438564-OS.jpg",
        "--od-lesion", "images/16438564-lesion-OD.png",
        "--os-lesion", "images/16438564-lesion-OS.png",
        "--detection", "data/16438564-lesion-detection.json",
        "--mode", "auto",
        "--config", "config.yaml",
        "--output", "output_report/16438564_report_1.pdf",
    ]
    args = parse_args(input_args)
    valid, error = validate_args(args)
    if not valid:
        print(f"❌ 参数错误: {error}", file=sys.stderr)
        print("使用 --help 查看帮助信息", file=sys.stderr)
        sys.exit(1)

    config = load_config(args.config)
    print("⚙️  加载配置完成")

    loader = KnowledgeLoader()
    print(f"📚 加载知识库: {len(loader.load_diseases())} 种疾病")

    mcp_tools = load_mcp_tools(config)
    if mcp_tools:
        tools = mcp_tools
        print(f"🔧 通过 MCP 加载 {len(tools)} 个工具")
    else:
        tools = create_knowledge_tools(loader)
        print("🔧 初始化工具完成（本地）")

    vision_provider = create_vision_provider(config)
    print("👁️  初始化视觉模型完成")

    risk_llm = create_risk_llm(config)
    risk_agent = create_risk_agent(config, tools)
    print("⚕️  初始化风险评估 Agent 完成")

    detection_data = {}
    if args.detection:
        with open(args.detection, "r", encoding="utf-8") as f:
            detection_data = json.load(f)
        print(f"📊 加载检测数据: {args.detection}")

    image_paths = {}
    if args.od:
        image_paths["OD"] = args.od
    if args.os:
        image_paths["OS"] = args.os

    lesion_image_paths = {}
    if args.od_lesion:
        lesion_image_paths["OD"] = args.od_lesion
    if args.os_lesion:
        lesion_image_paths["OS"] = args.os_lesion

    output_path = args.output or _generate_output_path()
    report_id = _generate_report_id()

    initial_state = {
        "report_id": report_id,
        "image_paths": image_paths,
        "lesion_image_paths": lesion_image_paths,
        "detection_data": detection_data,
        "mode": args.mode,
        "output_path": output_path,
        "patient_info": {},
        "image_findings": {},
        "lesion_comparison": {},
        "risk_assessment": {},
        "generated_report": "",
        "report_approved": False,
        "pdf_path": "",
    }

    print(f"\n🚀 开始生成报告 (模式: {args.mode})")
    print(f"   报告编号: {report_id}")
    print(f"   右眼图像: {args.od or '未提供'}")
    print(f"   左眼图像: {args.os or '未提供'}")
    print(f"   检测数据: {args.detection or '未提供'}")
    print()

    workflow = create_report_workflow(loader, vision_provider, risk_agent, risk_llm)
    graph = workflow.compile()

    print("⚙️  工作流编译完成，开始执行...")
    print("-" * 40)

    try:
        final_state = graph.invoke(initial_state)
    except Exception as e:
        print(f"\n❌ 报告生成失败: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

    generated_report = final_state.get("generated_report", "")
    if generated_report:
        print(generated_report)
        print("-" * 40)

        md_output = os.path.splitext(output_path)[0] + ".md"
        os.makedirs(os.path.dirname(md_output) or ".", exist_ok=True)
        with open(md_output, "w", encoding="utf-8") as f:
            f.write(generated_report)
        print(f"\n📝 Markdown 报告已保存: {md_output}")

    pdf_path = final_state.get("pdf_path", "")
    is_fallback = final_state.get("renderer_fallback", False)

    if pdf_path:
        if is_fallback:
            print(f"\n📄 Markdown 报告已生成（PDF 渲染器不可用，已跳过 PDF 生成）")
        else:
            print(f"\n✅ 报告已生成: {pdf_path}")

    report_approved = final_state.get("report_approved", True)
    if not report_approved:
        print("⚠️  报告已被拒绝，已跳过 PDF 生成")
        sys.exit(0)

    print("\n🎉 报告生成完成！")


if __name__ == "__main__":
    main()
