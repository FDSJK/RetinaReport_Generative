import sys


def review_gate_node(state: dict, interactive: bool = True) -> dict:
    mode = state.get("mode", "auto")
    report = state.get("generated_report", "")

    if mode == "auto":
        return {"report_approved": True}

    if mode != "review":
        return {"report_approved": True}

    if not interactive:
        return {"report_approved": True}

    print("\n" + "=" * 60)
    print(report[:2000])
    print("=" * 60)

    while True:
        choice = input("\n是否批准此报告？(y/n): ").strip().lower()
        if choice in ("y", "yes"):
            return {"report_approved": True}
        elif choice in ("n", "no"):
            return {"report_approved": False}
        print("请输入 y 或 n")
