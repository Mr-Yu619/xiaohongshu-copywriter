import logging

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from prompt_toolkit import prompt as pt_prompt
from config import Config
from services.chat_service import ChatService
from services import db

logging.basicConfig(
    level=logging.INFO,
    format="  %(message)s",
)

console = Console()


def print_assistant(result: dict):
    """格式化展示助手回复"""
    msg_type = result["type"]
    content = result["content"]

    if msg_type == "chat":
        console.print(f"\n[bold green]🤖 助手:[/bold green] {content}")
    elif msg_type in ("pipeline", "feedback"):
        label = "文案生成" if msg_type == "pipeline" else "反馈改进"
        draft_text = Text()
        for line in content.split("\n"):
            if line.startswith("标题："):
                draft_text.append(f"{line}\n", style="bold magenta")
            elif line.startswith("标签："):
                draft_text.append(f"\n{'─' * 40}\n", style="dim")
                draft_text.append(f"{line}\n", style="cyan")
            elif line and not line[0].isalpha():
                # 以中文开头的段落（正文）
                draft_text.append(f"{line}\n", style="")
            else:
                draft_text.append(f"{line}\n", style="dim")
        console.print(Panel(
            draft_text,
            title=f"📋 {label}",
            border_style="green" if msg_type == "pipeline" else "yellow",
        ))


def main():
    # 启动时校验配置
    errors = Config.validate()
    if errors:
        console.print("[bold red]配置校验失败：[/bold red]")
        for err in errors:
            console.print(f"  - {err}")
        return

    console.print(Panel(
        "[bold]小红书文案智能助手[/bold]\n"
        "直接输入消息与我对话\n"
        "输入文案主题，我会自动生成小红书文案\n"
        "对生成的文案提出修改意见，我会帮你改进\n\n"
        "命令: /new 新建对话 | /history 历史会话 | /quit 退出",
        border_style="blue",
    ))

    chat = ChatService()

    while True:
        console.print()
        user_input = pt_prompt("\n你: ")

        # 命令处理
        if user_input.strip() == "/quit":
            console.print("[dim]再见！[/dim]")
            break
        elif user_input.strip() == "/new":
            chat.new_session()
            console.print("[yellow]已创建新会话[/yellow]")
            continue
        elif user_input.strip() == "/history":
            sessions = db.get_recent_sessions()
            if not sessions:
                console.print("[dim]暂无历史会话[/dim]")
            else:
                for s in sessions:
                    console.print(f"  会话 #{s['id']} | {s['created_at']} | {s['msg_count']} 条消息")
            continue
        elif not user_input.strip():
            continue

        # 处理消息
        try:
            result = chat.handle_message(user_input)
            print_assistant(result)
        except Exception as e:
            console.print(f"[bold red]出错了: {e}[/bold red]")


if __name__ == "__main__":
    main()
