import logging

from agents.base import BaseAgent
from models.schemas import Evaluation, EvaluationOutput, State
from config import Config

logger = logging.getLogger(__name__)


class EvaluatorAgent(BaseAgent):
    """评估Agent：从多个维度评估文案质量，诊断问题并给出改进方案"""

    name = "Evaluator"
    description = "评估文案质量，诊断问题，给出改进方案"

    SYSTEM_PROMPT = """你是一个严格的小红书内容审核编辑，以挑剔的眼光评估文案质量。
你的打分标准应该接近小红书真实用户的水准，不要放水。

分数锚点（严格遵守）：
- 1-3分：很差，标题无聊/正文空洞/完全不像小红书/结构混乱
- 4-5分：及格边缘，有基本结构但问题明显（标题不够吸引、内容泛泛而谈、标签不相关）
- 6-7分：中等水平，能看但不出彩，属于普通笔记的常见水平
- 8-9分：优秀，标题有吸引力、内容有干货、风格地道、互动引导自然
- 10分：极罕见，完美无瑕的爆款文案，不要轻易给10分

校准要求：
- 大多数普通文案应该在5-7分之间
- 8分以上代表"明显优于平均水平"
- 不要因为文案没有明显错误就给8分以上，8分以上需要"有明确的亮点"

四个维度分别打分，允许出现小数（如6.5、7.2）。

在评分之后，你需要诊断核心问题并给出改进方案（action）：

三种 action：
- rewrite_only：文案素材够用，但写法有问题（标题差/结构差/表达不够小红书风格）。直接重写即可。
- re_search：缺少具体数据、事实支撑或最新信息。需要补充搜索后重写。
  此时必须在 recommended_keywords 里给出需要搜索的关键词（1-3个）。
- re_plan：整体方向偏了，风格/受众/角度不对。需要重新规划后再写。

判断规则：
- "标题不吸引人"、"语气太平"、"结构可以更好" → rewrite_only
- "缺少数据支撑"、"引用的信息过时"、"内容空洞没有干货" → re_search
- "风格不对，像技术文档不像小红书笔记"、"目标受众理解有误" → re_plan

如果是 rewrite_only，recommended_keywords 留空。"""

    TOOL_SCHEMA = {
        "description": "评估小红书文案质量并诊断问题",
        "parameters": {
            "type": "object",
            "properties": {
                "scores": {
                    "type": "object",
                    "description": "四个维度的打分",
                    "properties": {
                        "吸引力": {"type": "number"},
                        "专业性": {"type": "number"},
                        "风格匹配度": {"type": "number"},
                        "完整度": {"type": "number"},
                    },
                    "required": ["吸引力", "专业性", "风格匹配度", "完整度"],
                },
                "strengths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "优点列表",
                },
                "weaknesses": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "不足列表",
                },
                "suggestions": {
                    "type": "string",
                    "description": "具体修改建议",
                },
                "diagnosis": {
                    "type": "string",
                    "description": "一句话诊断核心问题",
                },
                "action": {
                    "type": "string",
                    "enum": ["rewrite_only", "re_search", "re_plan"],
                    "description": "改进方案",
                },
                "recommended_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "action为re_search时，建议搜索的关键词",
                },
            },
            "required": ["scores", "strengths", "weaknesses", "suggestions", "diagnosis", "action", "recommended_keywords"],
        }
    }

    def run(self, state: State) -> State:
        draft = state.draft
        outline = state.outline

        user_prompt = f"""请评估以下小红书文案：

【主题】{state.topic}
【风格要求】{outline.tone}

【文案标题】{draft.title}

【文案正文】{draft.body}

【标签】{' '.join(draft.tags)}"""

        eval_output = self._call_llm_tool(
            self.SYSTEM_PROMPT,
            user_prompt,
            self.TOOL_SCHEMA,
            "evaluate_draft",
            EvaluationOutput,
        )

        scores = eval_output.scores
        overall = sum(scores.values()) / len(scores) if scores else 0

        state.evaluation = Evaluation(
            overall_score=round(overall, 1),
            scores=scores,
            strengths=eval_output.strengths,
            weaknesses=eval_output.weaknesses,
            suggestions=eval_output.suggestions,
            passed=overall >= Config.EVALUATE_PASS_SCORE,
            diagnosis=eval_output.diagnosis,
            action=eval_output.action,
            recommended_keywords=eval_output.recommended_keywords,
        )

        status = "通过" if state.evaluation.passed else "未通过"
        logger.info("总分: %s/10 (%s)", state.evaluation.overall_score, status)
        for dim, score in scores.items():
            logger.info("  %s: %s", dim, score)
        if not state.evaluation.passed:
            logger.info("诊断: %s", state.evaluation.diagnosis)
            logger.info("方案: %s", state.evaluation.action)
            if eval_output.recommended_keywords:
                logger.info("建议搜索: %s", eval_output.recommended_keywords)
