import logging

from agents.base import BaseAgent
from models.schemas import ReviewOutput, ReviewedMaterial, State

logger = logging.getLogger(__name__)


class ReviewerAgent(BaseAgent):
    """审核Agent：审核搜索素材来源的可靠性，过滤低质量内容"""

    name = "Reviewer"
    description = "审核搜索结果来源的可靠性，过滤并标注可信度"

    SYSTEM_PROMPT = """你是一个信息来源审核专家。对搜索结果逐条评估来源可靠性和内容价值。
评估标准：来源可信度、内容相关性、内容质量。

关于信息时效性的判断：
- 如果主题与科技、新闻、流行趋势、产品评测等强时效性话题相关，需严格评估信息是否过时
- 如果主题与历史、文化、经典、方法论等时效性不敏感的话题相关，放宽时效性要求，即使文章较老也可以给予高分
- 不要因为文章发布时间早就直接扣分，要结合主题综合判断

对每条结果给出1-10分的可信度评分和一句话理由。"""

    TOOL_SCHEMA = {
        "description": "审核搜索结果的可靠性",
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "index": {"type": "integer", "description": "搜索结果的序号（从1开始）"},
                            "credibility": {"type": "integer", "description": "可信度评分1-10"},
                            "reason": {"type": "string", "description": "判定理由"},
                        },
                        "required": ["index", "credibility", "reason"],
                    },
                    "description": "每条搜索结果的审核结果",
                },
                "summary": {
                    "type": "string",
                    "description": "审核总结",
                },
            },
            "required": ["items", "summary"],
        }
    }

    def run(self, state: State) -> State:
        results = state.search_material.results

        # 格式化搜索结果
        results_text = ""
        for i, r in enumerate(results):
            results_text += f"\n[{i+1}] 标题: {r.title}\n    链接: {r.url}\n    摘要: {r.snippet}\n"

        user_prompt = f"文案主题：{state.topic}\n\n请审核以下搜索结果：\n{results_text}"

        review = self._call_llm_tool(
            self.SYSTEM_PROMPT,
            user_prompt,
            self.TOOL_SCHEMA,
            "review_results",
            ReviewOutput,
        )

        # 根据审核结果拆分
        verified = []
        removed = []
        for item in review.items:
            idx = item.index - 1
            if 0 <= idx < len(results):
                entry = {
                    "title": results[idx].title,
                    "url": results[idx].url,
                    "snippet": results[idx].snippet,
                    "credibility": item.credibility,
                    "reason": item.reason,
                }
                if item.credibility >= 7:
                    verified.append(entry)
                else:
                    removed.append(entry)

        state.reviewed_material = ReviewedMaterial(
            verified_results=verified,
            removed_results=removed,
            review_summary=review.summary,
        )

        logger.info("保留 %d 条，过滤 %d 条", len(verified), len(removed))
        logger.info("审核总结: %s", review.summary)
