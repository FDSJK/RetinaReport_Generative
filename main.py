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
from src.knowledge.loader import KnowledgeLoader
from src.knowledge.tools import create_knowledge_tools
from src.graph.workflow import create_report_workflow


def parse_args() -> argparse.Namespace:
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
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple:
    if args.mode not in ("auto", "review"):
        return False, f"不支持的模式: {args.mode}，可用模式: auto, review"

    if not args.od and not args.os:
        return False, "至少需要提供一只眼睛的图像 (--od 或 --os)"

    if args.od and not os.path.exists(args.od):
        return False, f"右眼图像文件不存在: {args.od}"

    if args.os and not os.path.exists(args.os):
        return False, f"左眼图像文件不存在: {args.os}"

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
    args = parse_args()
    valid, error = validate_args(args)
    if not valid:
        print(f"❌ 参数错误: {error}", file=sys.stderr)
        print("使用 --help 查看帮助信息", file=sys.stderr)
        sys.exit(1)

    config = load_config(args.config)
    print("⚙️  加载配置完成")

    loader = KnowledgeLoader()
    print(f"📚 加载知识库: {len(loader.load_diseases())} 种疾病")

    tools = create_knowledge_tools(loader)
    print("🔧 初始化工具完成")

    vision_provider = create_vision_provider(config)
    print("👁️  初始化视觉模型完成")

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

    output_path = args.output or _generate_output_path()
    report_id = _generate_report_id()

    initial_state = {
        "report_id": report_id,
        "image_paths": image_paths,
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

    workflow = create_report_workflow(loader, vision_provider, tools)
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
