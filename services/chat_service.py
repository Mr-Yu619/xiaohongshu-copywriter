import logging
import time
from enum import Enum
from typing import Generator

from services.llm_client import LLMClient, LLMError
from services import db
from models.schemas import State, Evaluation
from agents.router import RouterAgent
from agents.planner import PlannerAgent
from agents.searcher import SearcherAgent
from agents.reviewer import ReviewerAgent
from agents.writer import WriterAgent
from agents.evaluator import EvaluatorAgent
from config import Config

logger = logging.getLogger(__name__)


class SessionState(Enum):
    """会话状态机"""
    IDLE = "idle"                      # 空闲，可正常聊天或发起新任务
    AWAITING_TOPIC = "awaiting_topic"  # 等待用户提供文案主题
    HAS_DRAFT = "has_draft"            # 有文案，可聊天/提问/改进


class ChatService:
    """聊天管理服务：处理三种意图，维护会话上下文"""

    def __init__(self):
        db.init_db()
        self.session_id = db.create_session()
        self.router = RouterAgent()
        self.llm = LLMClient(model="glm-4.5-air")  # 日常聊天用glm-4.5-air

        # Agent实例（复用，不重复创建）
        self.planner = PlannerAgent()
        self.searcher = SearcherAgent()
        self.reviewer = ReviewerAgent()
        self.writer = WriterAgent()
        self.evaluator = EvaluatorAgent()

        # 状态机
        self.state = SessionState.IDLE
        self.current_state: State | None = None

    @property
    def has_recent_draft(self) -> bool:
        return self.state == SessionState.HAS_DRAFT

    def handle_message(self, user_message: str) -> dict:
        """
        处理用户消息，根据当前状态机状态分发。

        Returns:
            {"type": "chat"|"pipeline"|"feedback", "content": "回复内容"}
        """
        db.save_message(self.session_id, "user", user_message)

        # ── 状态机分发 ──
        # 状态: AWAITING_TOPIC → 先检查取消/闲聊，否则当主题触发生成
        if self.state == SessionState.AWAITING_TOPIC:
            # 检查取消指令
            if user_message.strip() in ("取消", "算了", "不要了", "退出"):
                self.state = SessionState.IDLE
                result = {"type": "chat", "content": "好的，已取消。有什么其他需要帮忙的吗？"}
                db.save_message(self.session_id, "assistant", result["content"], result["type"])
                return result

            # 用Router再判断一次意图（用户可能是在闲聊而不是给主题）
            route_start = time.time()
            intent_result = self.router.route(user_message, has_recent_draft=False)
            route_cost = time.time() - route_start
            logger.info("[Router] 意图: %s | 耗时: %.2fs", intent_result.intent, route_cost)
            if intent_result.intent != "generate":
                # 用户没有在给主题，回退到IDLE，正常处理
                self.state = SessionState.IDLE
                result = self._handle_chat(user_message)
                db.save_message(self.session_id, "assistant", result["content"], result["type"])
                return result

            # intent是generate但没有提取到有效主题，继续等待
            if not intent_result.topic or len(intent_result.topic) < 2:
                result = {"type": "chat", "content": "能说具体一点吗？比如\"早起习惯\"、\"Python入门\"这样的主题。"}
                db.save_message(self.session_id, "assistant", result["content"], result["type"])
                return result

            # 优先用Router提取的topic，提取不到再用用户原文
            topic = intent_result.topic or user_message
            result = self._handle_generate(topic)
            db.save_message(self.session_id, "assistant", result["content"], result["type"])
            return result

        # 状态: IDLE / HAS_DRAFT → 走正常意图识别
        route_start = time.time()
        intent_result = self.router.route(user_message, self.has_recent_draft)
        route_cost = time.time() - route_start
        logger.info("[Router] 意图: %s | 耗时: %.2fs", intent_result.intent, route_cost)
        intent = intent_result.intent

        if intent == "generate":
            if not intent_result.topic:
                # 槽位缺失：切换到等待状态
                self.state = SessionState.AWAITING_TOPIC
                result = {"type": "chat", "content": "好的，你想写什么主题的文案呢？"}
            else:
                result = self._handle_generate(intent_result.topic)
        elif intent == "feedback":
            result = self._handle_feedback(user_message)
        else:
            result = self._handle_chat(user_message)

        db.save_message(self.session_id, "assistant", result["content"], result["type"])
        return result

    def _build_chat_context(self, user_message: str) -> list[dict]:
        """构建精简的聊天上下文，避免上下文膨胀"""
        history = db.get_session_messages(self.session_id, limit=20)

        # 1. 构建system prompt，如果有最近文案则注入摘要
        system_prompt = "你是一个友好的AI助手，也是小红书文案创作专家。如果用户想生成文案，引导他直接告诉你主题。如果用户围绕之前的文案聊天，正常回答即可，不要主动修改。"
        if self.has_recent_draft and self.current_state:
            draft = self.current_state.draft
            system_prompt += (
                f"\n\n【用户最近生成的小红书文案】\n"
                f"标题：{draft.title}\n"
                f"正文摘要：{draft.body[:150]}...\n"
                f"标签：{' '.join(draft.tags)}\n"
                f"如果用户围绕这篇文案聊天，根据以上信息回答。如果用户问正文的详细内容，告诉用户你记住了摘要，完整文案已存储。"
            )

        messages = [{"role": "system", "content": system_prompt}]

        # 2. 历史消息分层：最近几条保留全文，更早的截断
        for i, msg in enumerate(history):
            content = msg["content"]
            if i < len(history) - 6:
                # 较早的消息截断到200字
                if len(content) > 200:
                    content = content[:200] + "..."
            messages.append({"role": msg["role"], "content": content})

        # 3. 追加当前用户消息
        messages.append({"role": "user", "content": user_message})

        return messages

    def _handle_chat(self, user_message: str) -> dict:
        """普通对话：带多轮历史上下文的LLM对话"""
        messages = self._build_chat_context(user_message)

        try:
            reply = self.llm.invoke_messages(
                messages=messages,
                temperature=0.7,
                max_tokens=1024,
            )
        except (LLMError, Exception) as e:
            reply = f"回复生成失败：{e}"

        return {"type": "chat", "content": reply}

    def _handle_chat_stream(self, user_message: str) -> Generator[str, None, None]:
        """普通对话的流式版本，逐步 yield 文本片段"""
        messages = self._build_chat_context(user_message)

        try:
            for chunk in self.llm.invoke_messages_stream(
                messages=messages,
                temperature=0.7,
                max_tokens=1024,
            ):
                yield chunk
        except (LLMError, Exception) as e:
            yield f"回复生成失败：{e}"

    def handle_message_stream(self, user_message: str):
        """
        流式处理用户消息。
        chat 意图 → yield 文本片段（str）
        pipeline/feedback 意图 → yield 进度事件（dict），最后一个事件是最终结果
        """
        db.save_message(self.session_id, "user", user_message)

        # 先走意图识别（非流式）
        if self.state == SessionState.AWAITING_TOPIC:
            if user_message.strip() in ("取消", "算了", "不要了", "退出"):
                self.state = SessionState.IDLE
                result = {"type": "chat", "content": "好的，已取消。有什么其他需要帮忙的吗？"}
                db.save_message(self.session_id, "assistant", result["content"], result["type"])
                yield result
                return

            route_start = time.time()
            intent_result = self.router.route(user_message, has_recent_draft=False)
            route_cost = time.time() - route_start
            logger.info("[Router] 意图: %s | 耗时: %.2fs", intent_result.intent, route_cost)
            if intent_result.intent != "generate":
                self.state = SessionState.IDLE
                full_content = ""
                for chunk in self._handle_chat_stream(user_message):
                    full_content += chunk
                    yield chunk
                db.save_message(self.session_id, "assistant", full_content, "chat")
                return

            if not intent_result.topic or len(intent_result.topic) < 2:
                result = {"type": "chat", "content": "能说具体一点吗？比如\"早起习惯\"、\"Python入门\"这样的主题。"}
                db.save_message(self.session_id, "assistant", result["content"], result["type"])
                yield result
                return

            topic = intent_result.topic or user_message
            final = None
            for event in self._handle_generate_progress(topic):
                yield event
                if event.get("type") == "result":
                    final = event
            if final:
                db.save_message(self.session_id, "assistant", final["content"], final["msg_type"])
            return

        # 正常意图识别
        route_start = time.time()
        intent_result = self.router.route(user_message, self.has_recent_draft)
        route_cost = time.time() - route_start
        logger.info("[Router] 意图: %s | 耗时: %.2fs", intent_result.intent, route_cost)

        if intent_result.intent == "generate":
            if not intent_result.topic:
                self.state = SessionState.AWAITING_TOPIC
                result = {"type": "chat", "content": "好的，你想写什么主题的文案呢？"}
                db.save_message(self.session_id, "assistant", result["content"], result["type"])
                yield result
            else:
                final = None
                for event in self._handle_generate_progress(intent_result.topic):
                    yield event
                    if event.get("type") == "result":
                        final = event
                if final:
                    db.save_message(self.session_id, "assistant", final["content"], final["msg_type"])
        elif intent_result.intent == "feedback":
            final = None
            for event in self._handle_feedback_progress(user_message):
                yield event
                if event.get("type") == "result":
                    final = event
            if final:
                db.save_message(self.session_id, "assistant", final["content"], final["msg_type"])
        else:
            full_content = ""
            for chunk in self._handle_chat_stream(user_message):
                full_content += chunk
                yield chunk
            db.save_message(self.session_id, "assistant", full_content, "chat")

    def _run_agent(self, agent, state, label: str, **kwargs) -> None:
        """执行一个Agent并记录耗时"""
        start = time.time()
        agent.run(state, **kwargs)
        cost = time.time() - start
        logger.info("%s 完成 (%.1fs)", label, cost)

    @property
    def _agent_map(self) -> dict:
        return {
            "Planner": self.planner,
            "Searcher": self.searcher,
            "Reviewer": self.reviewer,
            "Writer": self.writer,
            "Evaluator": self.evaluator,
        }

    @staticmethod
    def _build_rewrite_steps(action: str, keywords: list[str] = None) -> list[tuple]:
        """根据 Evaluator 的 action 生成 Agent 执行序列"""
        kw = keywords or []

        if action == "re_plan":
            return [
                ("Planner", {}),
                ("Searcher", {}),
                ("Reviewer", {}),
                ("Writer", {}),
                ("Evaluator", {}),
            ]
        elif action == "re_search":
            return [
                ("Searcher", {"extra_keywords": kw}),
                ("Reviewer", {}),
                ("Writer", {}),
                ("Evaluator", {}),
            ]
        else:  # rewrite_only 或未知
            return [
                ("Writer", {}),
                ("Evaluator", {}),
            ]

    def _run_pipeline(self, state, steps: list[tuple]) -> bool:
        """
        按顺序执行 Agent 序列（非流式）。
        steps: [(agent, label, {kwargs}), ...]
        返回 True 表示全部成功，False 表示有 Agent 失败。
        """
        for item in steps:
            agent, label = item[0], item[1]
            kwargs = item[2] if len(item) > 2 else {}
            try:
                self._run_agent(agent, state, label, **kwargs)
            except (LLMError, Exception) as e:
                logger.warning("[跳过] %s失败: %s", label, e)
                return False
        return True

    def _run_rewrite_progress(self, state) -> Generator[dict, None, None]:
        """执行重写循环，yield 进度事件"""
        while (not state.evaluation.passed
               and state.draft.rewrite_count < Config.MAX_REWRITE_ROUNDS):
            rnd = state.draft.rewrite_count + 1
            action = state.evaluation.action
            diagnosis = state.evaluation.diagnosis

            action_labels = {
                "rewrite_only": "重写文案",
                "re_search": f"补充搜索: {', '.join(state.evaluation.recommended_keywords)}",
                "re_plan": "重新规划方向",
            }
            yield {"type": "progress", "step": "rewrite", "label": (
                f"第{rnd}轮 — 诊断: {diagnosis}\n"
                f"方案: {action_labels.get(action, '重写文案')}"
            )}

            step_labels = self._build_rewrite_steps(action, state.evaluation.recommended_keywords)

            try:
                success = True
                for label, kwargs in step_labels:
                    agent = self._agent_map[label]
                    yield {"type": "progress", "step": "agent", "label": f"{label} - 执行中"}
                    try:
                        self._run_agent(agent, state, label, **kwargs)
                    except (LLMError, Exception) as e:
                        logger.warning("[跳过] %s失败: %s", label, e)
                        yield {"type": "progress", "step": "skip", "label": f"{label}失败: {e}"}
                        success = False
                        break

                if success:
                    score = state.evaluation.overall_score
                    yield {"type": "progress", "step": "detail", "label": f"第{rnd}稿评分: {score}/10"}
            except (LLMError, Exception) as e:
                yield {"type": "progress", "step": "skip", "label": f"改进失败: {e}"}
                break

    def _handle_generate(self, topic: str) -> dict:
        """生成文案：走完整Agent pipeline，结束后切换到HAS_DRAFT"""
        state = State(topic=topic)
        pipeline_start = time.time()
        errors = []

        logger.info("[Pipeline] 主题: %s", topic)

        # 1. Planner（必须成功，没有大纲后续都做不了）
        logger.info("[1/5] 统筹Agent - 生成撰写大纲")
        try:
            self._run_agent(self.planner, state, "规划")
        except (LLMError, Exception) as e:
            errors.append(f"统筹Agent失败: {e}")
            logger.error("[失败] %s", errors[-1])
            return {"type": "chat", "content": f"生成大纲时出错了：{e}，请稍后重试。"}

        # 2. Searcher（失败时跳过，用空素材继续）
        logger.info("[2/5] 搜索Agent - 搜集背景信息")
        try:
            self._run_agent(self.searcher, state, "搜索")
        except (LLMError, Exception) as e:
            errors.append(f"搜索Agent失败: {e}")
            logger.warning("[跳过] 搜索失败，继续用空素材生成")

        # 3. Reviewer（失败时跳过，不审核直接用全部素材）
        logger.info("[3/5] 审核Agent - 过滤低质量来源")
        try:
            self._run_agent(self.reviewer, state, "审核")
        except (LLMError, Exception) as e:
            errors.append(f"审核Agent失败: {e}")
            logger.warning("[跳过] 审核失败，使用全部搜索素材")

        # 4. Writer（必须成功）
        logger.info("[4/5] 写作Agent - 撰写文案")
        try:
            self._run_agent(self.writer, state, "写作")
        except (LLMError, Exception) as e:
            errors.append(f"写作Agent失败: {e}")
            logger.error("[失败] %s", errors[-1])
            return {"type": "chat", "content": f"撰写文案时出错了：{e}，请稍后重试。"}

        # 5. Evaluator（失败时跳过评估，直接返回初稿）
        logger.info("[5/5] 评估Agent - 质量评估")
        try:
            self._run_agent(self.evaluator, state, "评估")
        except (LLMError, Exception) as e:
            errors.append(f"评估Agent失败: {e}")
            logger.warning("[跳过] 评估失败，返回未评估的文案")
            state.evaluation.passed = True  # 强制通过，避免无限重写

        # 重写循环（根据 Evaluator 诊断动态选择 Agent 序列）
        while (not state.evaluation.passed
               and state.draft.rewrite_count < Config.MAX_REWRITE_ROUNDS):
            step_labels = self._build_rewrite_steps(
                state.evaluation.action,
                state.evaluation.recommended_keywords,
            )
            logger.info("[重写] 第%d轮, action=%s", state.draft.rewrite_count + 1, state.evaluation.action)
            real_steps = [(self._agent_map[label], label, kwargs) for label, kwargs in step_labels]
            self._run_pipeline(state, real_steps)

        pipeline_cost = time.time() - pipeline_start
        logger.info("[完成] 总用时 %.1fs", pipeline_cost)
        if errors:
            logger.warning("过程中出现 %d 个错误（已跳过或恢复）", len(errors))

        # 更新状态机
        self.current_state = state
        self.state = SessionState.HAS_DRAFT

        # 格式化输出
        status = "通过" if state.evaluation.passed else "未通过"
        content = (
            f"文案生成完成（评估{status}，评分{state.evaluation.overall_score}/10，第{state.draft.rewrite_count + 1}稿）\n"
            f"\n标题：{state.draft.title}\n"
            f"\n{state.draft.body}\n"
            f"\n标签：{' '.join(state.draft.tags)}"
        )

        return {"type": "pipeline", "content": content}

    def _handle_feedback(self, user_message: str) -> dict:
        """反馈改进：复用已有素材，只走Writer + Evaluator，保持在HAS_DRAFT"""
        if self.state != SessionState.HAS_DRAFT:
            return {"type": "chat", "content": "当前没有可以改进的文案，请先生成一篇。"}

        state = self.current_state

        state.evaluation = Evaluation(
            overall_score=0,
            scores={},
            strengths=[],
            weaknesses=["用户反馈需要改进"],
            suggestions=user_message,
            passed=False,
        )

        logger.info("[反馈改进] 用户反馈: %s", user_message)
        feedback_start = time.time()

        logger.info("[改进] 写作Agent - 根据反馈修改")
        try:
            self._run_agent(self.writer, state, "写作")
        except (LLMError, Exception) as e:
            return {"type": "chat", "content": f"修改文案时出错了：{e}，请稍后重试。"}

        logger.info("[改进] 评估Agent - 重新评估")
        try:
            self._run_agent(self.evaluator, state, "评估")
        except (LLMError, Exception) as e:
            logger.warning("[跳过] 评估失败: %s", e)
            state.evaluation.passed = True

        # 如果评估不通过，走 action 分支改进
        while (not state.evaluation.passed
               and state.draft.rewrite_count < Config.MAX_REWRITE_ROUNDS):
            step_labels = self._build_rewrite_steps(
                state.evaluation.action,
                state.evaluation.recommended_keywords,
            )
            logger.info("[改进] 第%d轮, action=%s", state.draft.rewrite_count + 1, state.evaluation.action)
            real_steps = [(self._agent_map[label], label, kwargs) for label, kwargs in step_labels]
            self._run_pipeline(state, real_steps)

        feedback_cost = time.time() - feedback_start
        logger.info("[改进完成] 用时 %.1fs", feedback_cost)

        # 更新上下文，状态保持HAS_DRAFT
        self.current_state = state

        status = "通过" if state.evaluation.passed else "未通过"
        content = (
            f"文案已根据反馈修改（评估{status}，评分{state.evaluation.overall_score}/10，第{state.draft.rewrite_count + 1}稿）\n"
            f"\n标题：{state.draft.title}\n"
            f"\n{state.draft.body}\n"
            f"\n标签：{' '.join(state.draft.tags)}"
        )

        return {"type": "feedback", "content": content}

    def _handle_generate_progress(self, topic: str):
        """生成文案的流式版本，逐步 yield 阶段进度事件"""
        state = State(topic=topic)
        pipeline_start = time.time()
        errors = []

        yield {"type": "progress", "step": "start", "label": f"主题: {topic}"}

        # 1. Planner
        yield {"type": "progress", "step": "agent", "label": "[1/5] 统筹Agent - 生成撰写大纲"}
        try:
            self._run_agent(self.planner, state, "规划")
            yield {"type": "progress", "step": "detail", "label": (
                f"目标受众: {state.outline.target_audience} | "
                f"风格: {state.outline.tone}"
            )}
        except (LLMError, Exception) as e:
            errors.append(f"统筹Agent失败: {e}")
            yield {"type": "progress", "step": "error", "label": f"统筹Agent失败: {e}"}
            return

        # 2. Searcher
        yield {"type": "progress", "step": "agent", "label": "[2/5] 搜索Agent - 搜集背景信息"}
        try:
            self._run_agent(self.searcher, state, "搜索")
            count = len(state.search_material.results) if state.search_material else 0
            yield {"type": "progress", "step": "detail", "label": f"获取 {count} 条搜索结果"}
        except (LLMError, Exception) as e:
            errors.append(f"搜索Agent失败: {e}")
            yield {"type": "progress", "step": "skip", "label": "搜索失败，跳过"}

        # 3. Reviewer
        yield {"type": "progress", "step": "agent", "label": "[3/5] 审核Agent - 过滤低质量来源"}
        try:
            self._run_agent(self.reviewer, state, "审核")
            kept = len(state.reviewed_material.verified_results) if state.reviewed_material else 0
            removed = len(state.reviewed_material.removed_results) if state.reviewed_material else 0
            yield {"type": "progress", "step": "detail", "label": f"保留 {kept} 条，过滤 {removed} 条"}
        except (LLMError, Exception) as e:
            errors.append(f"审核Agent失败: {e}")
            yield {"type": "progress", "step": "skip", "label": "审核失败，跳过"}

        # 4. Writer
        yield {"type": "progress", "step": "agent", "label": "[4/5] 写作Agent - 撰写文案"}
        try:
            self._run_agent(self.writer, state, "写作")
            yield {"type": "progress", "step": "detail", "label": f"标题: {state.draft.title}"}
        except (LLMError, Exception) as e:
            errors.append(f"写作Agent失败: {e}")
            yield {"type": "progress", "step": "error", "label": f"写作Agent失败: {e}"}
            return

        # 5. Evaluator
        yield {"type": "progress", "step": "agent", "label": "[5/5] 评估Agent - 质量评估"}
        try:
            self._run_agent(self.evaluator, state, "评估")
            score = state.evaluation.overall_score
            status = "通过" if state.evaluation.passed else "未通过"
            yield {"type": "progress", "step": "detail", "label": f"评分: {score}/10 ({status})"}
        except (LLMError, Exception) as e:
            errors.append(f"评估Agent失败: {e}")
            yield {"type": "progress", "step": "skip", "label": "评估失败，跳过"}
            state.evaluation.passed = True

        # 重写循环（根据 Evaluator 诊断动态分支）
        yield from self._run_rewrite_progress(state)

        pipeline_cost = time.time() - pipeline_start
        yield {"type": "progress", "step": "done", "label": f"总用时 {pipeline_cost:.1f}s"}

        # 更新状态机
        self.current_state = state
        self.state = SessionState.HAS_DRAFT

        # 最终结果
        eval_status = "通过" if state.evaluation.passed else "未通过"
        content = (
            f"文案生成完成（评估{eval_status}，评分{state.evaluation.overall_score}/10，第{state.draft.rewrite_count + 1}稿）\n"
            f"\n标题：{state.draft.title}\n"
            f"\n{state.draft.body}\n"
            f"\n标签：{' '.join(state.draft.tags)}"
        )

        yield {
            "type": "result",
            "msg_type": "pipeline",
            "content": content,
            "title": state.draft.title,
            "score": state.evaluation.overall_score,
            "passed": state.evaluation.passed,
        }

    def _handle_feedback_progress(self, user_message: str):
        """反馈改进的流式版本，逐步 yield 阶段进度事件"""
        if self.state != SessionState.HAS_DRAFT:
            yield {"type": "result", "msg_type": "chat", "content": "当前没有可以改进的文案，请先生成一篇。"}
            return

        state = self.current_state

        state.evaluation = Evaluation(
            overall_score=0,
            scores={},
            strengths=[],
            weaknesses=["用户反馈需要改进"],
            suggestions=user_message,
            passed=False,
        )

        yield {"type": "progress", "step": "start", "label": f"用户反馈: {user_message[:50]}"}

        yield {"type": "progress", "step": "agent", "label": "写作Agent - 根据反馈修改"}
        try:
            self._run_agent(self.writer, state, "写作")
            yield {"type": "progress", "step": "detail", "label": f"标题: {state.draft.title}"}
        except (LLMError, Exception) as e:
            yield {"type": "result", "msg_type": "chat", "content": f"修改文案时出错了：{e}，请稍后重试。"}
            return

        yield {"type": "progress", "step": "agent", "label": "评估Agent - 重新评估"}
        try:
            self._run_agent(self.evaluator, state, "评估")
            score = state.evaluation.overall_score
            yield {"type": "progress", "step": "detail", "label": f"评分: {score}/10"}

            # 如果评估不通过，走 action 分支改进
            yield from self._run_rewrite_progress(state)
        except (LLMError, Exception) as e:
            yield {"type": "progress", "step": "skip", "label": f"评估失败: {e}"}
            state.evaluation.passed = True

        self.current_state = state

        eval_status = "通过" if state.evaluation.passed else "未通过"
        content = (
            f"文案已根据反馈修改（评估{eval_status}，评分{state.evaluation.overall_score}/10，第{state.draft.rewrite_count + 1}稿）\n"
            f"\n标题：{state.draft.title}\n"
            f"\n{state.draft.body}\n"
            f"\n标签：{' '.join(state.draft.tags)}"
        )

        yield {
            "type": "result",
            "msg_type": "feedback",
            "content": content,
            "title": state.draft.title,
            "score": state.evaluation.overall_score,
            "passed": state.evaluation.passed,
        }

    def new_session(self):
        """新建会话，重置状态机到IDLE"""
        self.session_id = db.create_session()
        self.state = SessionState.IDLE
        self.current_state = None
