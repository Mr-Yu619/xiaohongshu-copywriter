import json
import logging

from agents.base import BaseAgent
from models.schemas import OutlineOutput, State
from services.search_client import SearchClient

logger = logging.getLogger(__name__)


class PlannerAgent(BaseAgent):
    """统筹Agent：通过 ReAct 循环先调研再规划，自主决定是否需要搜索"""

    name = "Planner"
    description = "调研话题背景，生成结构化撰写大纲"

    MAX_REACT_ROUNDS = 3

    REACT_SYSTEM_PROMPT = """你是一个资深的小红书内容策划专家。

你的工作方式：
1. 先分析主题，判断是否需要搜索来了解话题趋势、竞品角度、用户痛点
2. 如果需要，调用 web_search 搜索；如果对话题已经足够了解，直接生成大纲
3. 搜索后根据结果判断：信息够了就生成大纲，不够就换角度再搜一次
4. 最多搜索3次，之后必须生成大纲

调研方向建议：
- 话题在小红书的最新趋势和爆款切入角度
- 同类优质内容的常见套路
- 目标用户的真实痛点

决策原则：
- 不要为了搜索而搜索，如果话题很明确可以直接生成
- 搜索关键词要精准，每次搜索要有明确目的
- 优先选择差异化的角度，避开过度饱和的切入点"""

    REPLAN_SYSTEM_PROMPT = """你是一个资深的小红书内容策划专家。

之前的文案方案被评估为不合格，需要你重新规划。
你可以先搜索新信息来辅助决策，也可以直接根据反馈生成新大纲。
新大纲必须在方向、风格或角度上做出明显调整。"""

    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "搜索网络信息，用于了解话题背景、趋势、竞品等",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "搜索关键词"}
                    },
                    "required": ["query"],
                },
            }
        },
        {
            "type": "function",
            "function": {
                "name": "generate_outline",
                "description": "生成小红书文案撰写大纲",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target_audience": {
                            "type": "string",
                            "description": "目标受众，如'Python初学者、大学生、转行人员'",
                        },
                        "core_points": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "3-5个核心信息点，每项一个字符串",
                        },
                        "content_direction": {
                            "type": "string",
                            "description": "内容方向，从什么角度切入",
                        },
                        "tone": {
                            "type": "string",
                            "description": "文案风格，如'干货分享'、'种草推荐'、'测评对比'",
                        },
                        "search_keywords": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "5-8个搜索关键词，每项一个字符串",
                        },
                    },
                    "required": ["target_audience", "core_points", "content_direction", "tone", "search_keywords"],
                },
            }
        },
    ]

    def __init__(self):
        super().__init__()
        self.search_client = SearchClient()

    def run(self, state: State) -> None:
        if state.evaluation and state.evaluation.action == "re_plan":
            outline = self._replan(state)
        else:
            outline = self._plan_first(state.topic)

        state.outline = outline

        logger.info("目标受众: %s", outline.target_audience)
        logger.info("文案风格: %s", outline.tone)
        logger.info("核心卖点: %s", "、".join(outline.core_points))
        logger.info("搜索关键词: %s", "、".join(outline.search_keywords))

    def _plan_first(self, topic: str) -> OutlineOutput:
        user_prompt = f"请为主题「{topic}」做调研并生成小红书文案撰写大纲。"
        return self._react_loop(self.REACT_SYSTEM_PROMPT, user_prompt)

    def _replan(self, state: State) -> OutlineOutput:
        eval_info = state.evaluation
        old_outline = state.outline

        user_prompt = f"""主题：「{state.topic}」

【原方案】
- 目标受众: {old_outline.target_audience}
- 文案风格: {old_outline.tone}
- 内容方向: {old_outline.content_direction}
- 核心卖点: {'、'.join(old_outline.core_points)}

【评估诊断】
{eval_info.diagnosis}

【评估建议】
{eval_info.suggestions}

【主要不足】
{chr(10).join('- ' + w for w in eval_info.weaknesses)}

请根据以上反馈重新规划，在风格、角度或方向上做出明显调整。"""

        return self._react_loop(self.REPLAN_SYSTEM_PROMPT, user_prompt)

    def _react_loop(self, system_prompt: str, user_prompt: str) -> OutlineOutput:
        """ReAct 循环：LLM 自主选择 web_search 或 generate_outline"""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        for i in range(self.MAX_REACT_ROUNDS + 1):
            message = self.llm.invoke_tool_chat(messages, self.TOOLS)
            messages.append(message)

            tool_calls = message.get("tool_calls")
            if not tool_calls:
                logger.warning("[Planner ReAct] LLM未调用工具，回退到单次生成")
                return self._call_llm_tool(
                    system_prompt, user_prompt,
                    self.TOOLS[1]["function"], "generate_outline", OutlineOutput,
                )

            tool_call = tool_calls[0]
            func_name = tool_call["function"]["name"]
            func_args = json.loads(tool_call["function"]["arguments"])

            if func_name == "web_search":
                query = func_args["query"]
                logger.info("[Planner ReAct] 第%d轮搜索: %s", i + 1, query)

                search_result = self.search_client.search_with_summary(query)

                observation_parts = []
                if search_result["summary"]:
                    observation_parts.append(f"摘要: {search_result['summary']}")
                for r in search_result["results"][:5]:
                    observation_parts.append(f"- {r['title']}: {r['snippet']}")

                observation = "\n".join(observation_parts) if observation_parts else "搜索无结果"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": observation,
                })

            elif func_name == "generate_outline":
                logger.info("[Planner ReAct] 生成大纲（经过%d轮调研）", i)
                return OutlineOutput(**func_args)

        logger.warning("[Planner ReAct] 超过%d轮仍未生成大纲，强制生成", self.MAX_REACT_ROUNDS)
        return self._call_llm_tool(
            system_prompt, user_prompt,
            self.TOOLS[1]["function"], "generate_outline", OutlineOutput,
        )
