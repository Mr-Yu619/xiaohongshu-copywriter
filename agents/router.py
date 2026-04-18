import json
from dataclasses import dataclass

from services.llm_client import LLMClient
from agents.base import BaseAgent


@dataclass
class IntentResult:
    """意图识别结果"""

    intent: str        # "chat" / "generate" / "feedback"
    topic: str = ""    # generate时提取的主题


class RouterAgent(BaseAgent):
    """意图识别Agent：判断用户是想普通聊天、生成文案、还是对文案提反馈"""

    name = "Router"
    description = "识别用户意图：普通对话、生成文案、反馈改进"

    SYSTEM_PROMPT = """你是一个意图分类器，只回复JSON，不要任何其他内容。

三种意图：
- generate：用户明确要求生成或写一篇新的小红书文案/笔记
- feedback：用户对刚生成的文案提出明确的修改要求（必须是要求改具体内容）
- chat：普通对话、闲聊、提问、对文案的评价（夸奖/吐槽/感叹等）

区分原则：
- "写得不错" → chat
- "标题太普通，换一个" → feedback
- "帮我写一篇关于Python的文案" → generate
- "正文太短了" → feedback

关于topic的提取规则：
- topic必须是具体的主题内容，如"早起习惯"、"Python工具"、"健身餐"
- "文案"、"笔记"、"帖子"、"小红书"等通用词汇不是主题，如果用户只说了这些，topic填空字符串""


回复格式：
{"intent": "chat或generate或feedback", "topic": "仅generate时填写文案主题，其他情况为空字符串"}"""

    def run(self, state) -> None:
        """Router不参与Pipeline，此方法留空"""
        pass

    def __init__(self, model: str = "glm-4.7"):
        """Router使用独立的小模型，不走全局配置"""
        super().__init__()
        self.llm = LLMClient(model=model)

    def route(self, user_message: str, has_recent_draft: bool = False) -> IntentResult:
        """识别用户意图"""
        context = ""
        if has_recent_draft:
            context = "（有一篇刚生成的小红书文案）"

        user_prompt = f"{context}\n用户消息：{user_message}"

        raw = self._call_llm(self.SYSTEM_PROMPT, user_prompt)

        # 解析JSON
        try:
            # 清理可能的markdown包裹
            raw = raw.strip()
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1]
                if raw.endswith("```"):
                    raw = raw[:-3]
                raw = raw.strip()

            data = json.loads(raw)
            intent = str(data.get("intent", "chat")).strip().lower()
            topic = str(data.get("topic", "")).strip()
        except (json.JSONDecodeError, AttributeError):
            intent = "chat"
            topic = ""

        # 校正
        if intent not in ("chat", "generate", "feedback"):
            intent = "chat"
        if intent == "feedback" and not has_recent_draft:
            intent = "chat"

        return IntentResult(intent=intent, topic=topic)
