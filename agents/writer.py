import logging

from agents.base import BaseAgent
from models.schemas import Draft, DraftOutput, State

logger = logging.getLogger(__name__)


class WriterAgent(BaseAgent):
    """写作Agent：根据大纲和审核素材，撰写小红书风格文案"""

    name = "Writer"
    description = "根据大纲和素材撰写小红书风格文案"

    SYSTEM_PROMPT = """你是一个小红书爆款文案写手，深谙小红书用户的阅读偏好。
标题15-20字，可用emoji。正文口语化，善用分段和emoji。有干货有体验感。
结尾引导互动。3-5个话题标签。不要写成广告，不要过于学术。"""

    TOOL_SCHEMA = {
        "description": "生成小红书文案",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "文案标题，15-20字，吸引眼球",
                },
                "body": {
                    "type": "string",
                    "description": "正文内容，包含emoji和分段，口语化风格",
                },
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "3-5个话题标签，如#Python入门",
                },
            },
            "required": ["title", "body", "tags"],
        }
    }

    def run(self, state: State) -> State:
        outline = state.outline
        reviewed = state.reviewed_material
        search_material = state.search_material

        # 构建素材参考文本
        material_text = ""
        if reviewed:
            for item in reviewed.verified_results:
                material_text += f"\n- {item['title']}: {item['snippet']}"
        if search_material and search_material.ai_summary:
            material_text = f"\n{search_material.ai_summary}\n{material_text}"

        # 重写提示
        rewrite_hint = ""
        if state.draft is not None and state.evaluation is not None:
            rewrite_hint = f"""

【重写要求】这是第{state.draft.rewrite_count + 1}稿，请根据评估建议改进：
{state.evaluation.suggestions}

上次不足：{chr(10).join('- ' + w for w in state.evaluation.weaknesses)}"""

        user_prompt = f"""请根据以下信息撰写一篇小红书文案：

【主题】{state.topic}
【目标受众】{outline.target_audience}
【文案风格】{outline.tone}
【内容方向】{outline.content_direction}
【核心卖点】{chr(10).join('- ' + p for p in outline.core_points)}

【参考素材】{material_text}
{rewrite_hint}"""

        draft_output = self._call_llm_tool(
            self.SYSTEM_PROMPT,
            user_prompt,
            self.TOOL_SCHEMA,
            "generate_draft",
            DraftOutput,
        )

        rewrite_count = 0
        if state.draft is not None:
            rewrite_count = state.draft.rewrite_count + 1

        state.draft = Draft(
            title=draft_output.title,
            body=draft_output.body,
            tags=draft_output.tags,
            rewrite_count=rewrite_count,
        )

        label = "初稿" if rewrite_count == 0 else f"第{rewrite_count}稿"
        logger.info("%s生成完成", label)
        logger.info("标题: %s", state.draft.title)
