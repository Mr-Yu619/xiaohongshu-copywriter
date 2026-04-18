import argparse

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from models.schemas import State
from agents.planner import PlannerAgent
from agents.searcher import SearcherAgent
from agents.reviewer import ReviewerAgent
from agents.writer import WriterAgent
from agents.evaluator import EvaluatorAgent
from config import Config

console = Console()


def run_pipeline(topic: str):
    """执行完整的多Agent文案生成Pipeline"""

    # 初始化所有Agent
    planner = PlannerAgent()
    searcher = SearcherAgent()
    reviewer = ReviewerAgent()
    writer = WriterAgent()
    evaluator = EvaluatorAgent()

    # 初始化共享State
    state = State(topic=topic)

    console.print(Panel(
        f"[bold]{topic}[/bold]",
        title="小红书多Agent文案系统",
        border_style="blue",
    ))

    # Step 1: 统筹规划
    console.print("\n[bold cyan][1/5] 统筹Agent - 生成撰写大纲[/bold cyan]")
    planner.run(state)

    # Step 2: 搜索素材
    console.print("\n[bold cyan][2/5] 搜索Agent - 搜集背景信息[/bold cyan]")
    searcher.run(state)

    # Step 3: 审核素材
    console.print("\n[bold cyan][3/5] 审核Agent - 过滤低质量来源[/bold cyan]")
    reviewer.run(state)

    # Step 4: 写作 + 评估（含重写循环）
    console.print("\n[bold cyan][4/5] 写作Agent - 撰写文案[/bold cyan]")
    writer.run(state)

    console.print("\n[bold cyan][5/5] 评估Agent - 质量评估[/bold cyan]")
    evaluator.run(state)

    # 重写循环
    while (not state.evaluation.passed
           and state.draft.rewrite_count < Config.MAX_REWRITE_ROUNDS):
        console.print(f"\n[bold yellow]文案未通过评估，进入第{state.draft.rewrite_count + 1}轮重写...[/bold yellow]")
        writer.run(state)
        console.print("\n[bold cyan][5/5] 评估Agent - 重新评估[/bold cyan]")
        evaluator.run(state)

    # 输出最终结果
    if state.evaluation.passed:
        console.print("\n[bold green]文案评估通过！[/bold green]")
    else:
        console.print(f"\n[bold red]文案未通过评估（已重写{Config.MAX_REWRITE_ROUNDS}轮），输出当前版本[/bold red]")

    # 展示最终文案
    draft_text = Text()
    draft_text.append(f"{state.draft.title}\n", style="bold magenta")
    draft_text.append(f"{'─' * 40}\n\n", style="dim")
    draft_text.append(f"{state.draft.body}\n\n", style="")
    draft_text.append(f"{'─' * 40}\n", style="dim")
    draft_text.append(f"{' '.join(state.draft.tags)}\n", style="cyan")
    draft_text.append(f"\n评分: {state.evaluation.overall_score}/10  ", style="bold")
    draft_text.append(f"(第{state.draft.rewrite_count + 1}稿)", style="dim")

    console.print(Panel(
        draft_text,
        title="最终文案",
        border_style="green" if state.evaluation.passed else "red",
    ))

    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="小红书多Agent文案生成系统")
    parser.add_argument("--topic", type=str, required=True, help="文案主题")
    args = parser.parse_args()

    errors = Config.validate()
    if errors:
        console.print("[bold red]配置校验失败：[/bold red]")
        for err in errors:
            console.print(f"  - {err}")
        raise SystemExit(1)

    run_pipeline(args.topic)
