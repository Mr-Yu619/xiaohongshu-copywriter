import pytest
from unittest.mock import MagicMock, patch

from services.chat_service import ChatService, SessionState


# ============================================================
# 1. _build_rewrite_steps — Evaluator action → agent 序列
# ============================================================

class TestBuildRewriteSteps:
    """测试 Evaluator 的 action 如何映射到 agent 执行序列"""

    def test_rewrite_only_returns_writer_evaluator(self):
        steps = ChatService._build_rewrite_steps("rewrite_only")
        labels = [s[0] for s in steps]
        assert labels == ["Writer", "Evaluator"]

    def test_re_search_returns_searcher_reviewer_writer_evaluator(self):
        steps = ChatService._build_rewrite_steps("re_search", ["Python教程", "入门路径"])
        labels = [s[0] for s in steps]
        assert labels == ["Searcher", "Reviewer", "Writer", "Evaluator"]
        # 验证 extra_keywords 传递
        assert steps[0][1] == {"extra_keywords": ["Python教程", "入门路径"]}

    def test_re_search_default_empty_keywords(self):
        steps = ChatService._build_rewrite_steps("re_search")
        assert steps[0][1] == {"extra_keywords": []}

    def test_re_plan_returns_full_pipeline(self):
        steps = ChatService._build_rewrite_steps("re_plan")
        labels = [s[0] for s in steps]
        assert labels == ["Planner", "Searcher", "Reviewer", "Writer", "Evaluator"]

    def test_unknown_action_falls_back_to_rewrite_only(self):
        steps = ChatService._build_rewrite_steps("some_random_action")
        labels = [s[0] for s in steps]
        assert labels == ["Writer", "Evaluator"]


# ============================================================
# 2. _run_pipeline — 序列执行 + 错误跳过
# ============================================================

class TestRunPipeline:
    """测试 agent 序列的执行逻辑"""

    def setup_method(self):
        self.service = ChatService.__new__(ChatService)
        self.service.planner = MagicMock()
        self.service.searcher = MagicMock()
        self.service.reviewer = MagicMock()
        self.service.writer = MagicMock()
        self.service.evaluator = MagicMock()

    def _make_steps(self, action, keywords=None):
        step_labels = ChatService._build_rewrite_steps(action, keywords)
        return [(self.service._agent_map[label], label, kwargs) for label, kwargs in step_labels]

    def test_all_agents_execute_in_order(self):
        state = MagicMock()
        steps = self._make_steps("re_plan")
        result = self.service._run_pipeline(state, steps)

        self.service.planner.run.assert_called_once_with(state)
        self.service.searcher.run.assert_called_once_with(state)
        self.service.reviewer.run.assert_called_once_with(state)
        self.service.writer.run.assert_called_once_with(state)
        self.service.evaluator.run.assert_called_once_with(state)
        assert result is True

    def test_agent_failure_returns_false(self):
        state = MagicMock()
        self.service.searcher.run.side_effect = RuntimeError("搜索挂了")

        steps = self._make_steps("re_plan")
        result = self.service._run_pipeline(state, steps)

        # Searcher 失败后，后续 agent 不应该执行
        self.service.reviewer.run.assert_not_called()
        self.service.writer.run.assert_not_called()
        assert result is False

    def test_rewrite_only_only_runs_two_agents(self):
        state = MagicMock()
        steps = self._make_steps("rewrite_only")
        self.service._run_pipeline(state, steps)

        # 只有 Writer 和 Evaluator 被调用
        self.service.writer.run.assert_called_once()
        self.service.evaluator.run.assert_called_once()
        self.service.planner.run.assert_not_called()
        self.service.searcher.run.assert_not_called()


# ============================================================
# 3. 状态机转换
# ============================================================

class TestSessionStateMachine:
    """测试会话状态机的转换逻辑"""

    def setup_method(self):
        # mock 掉所有外部依赖，只测状态机
        with patch("services.chat_service.db"), \
             patch("services.chat_service.RouterAgent"), \
             patch("services.chat_service.LLMClient"):
            self.service = ChatService()

    def test_initial_state_is_idle(self):
        assert self.service.state == SessionState.IDLE
        assert not self.service.has_recent_draft

    def test_has_recent_draft_reflects_state(self):
        self.service.state = SessionState.HAS_DRAFT
        assert self.service.has_recent_draft is True

        self.service.state = SessionState.IDLE
        assert self.service.has_recent_draft is False


# ============================================================
# 4. Planner ReAct 循环（mock LLM + SearchClient）
# ============================================================

class TestPlannerReactLoop:
    """测试 Planner 的 ReAct 循环逻辑，不调真实 API"""

    def setup_method(self):
        from agents.planner import PlannerAgent
        self.planner = PlannerAgent()
        self.planner.search_client = MagicMock()

    def _mock_tool_response(self, func_name, func_args):
        """构造 invoke_tool_chat 返回值"""
        import json
        return {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_001",
                "type": "function",
                "function": {
                    "name": func_name,
                    "arguments": json.dumps(func_args),
                }
            }]
        }

    def test_direct_generate_without_search(self):
        """话题明确时，直接生成大纲不搜索"""
        outline_args = {
            "target_audience": "大学生",
            "core_points": ["学习方法"],
            "content_direction": "效率提升",
            "tone": "干货分享",
            "search_keywords": ["学习方法", "效率"],
        }
        self.planner.llm = MagicMock()
        self.planner.llm.invoke_tool_chat.return_value = self._mock_tool_response(
            "generate_outline", outline_args
        )

        outline = self.planner._react_loop("system", "主题：Python入门")

        assert outline.target_audience == "大学生"
        self.planner.search_client.search_with_summary.assert_not_called()

    def test_search_then_generate(self):
        """先搜索再生成"""
        self.planner.llm = MagicMock()
        self.planner.search_client.search_with_summary.return_value = {
            "results": [{"title": "测试", "snippet": "内容", "url": "http://x"}],
            "summary": "测试摘要",
        }

        # 第一轮：搜索
        self.planner.llm.invoke_tool_chat.side_effect = [
            self._mock_tool_response("web_search", {"query": "Python 小红书"}),
            # 第二轮：生成大纲
            self._mock_tool_response("generate_outline", {
                "target_audience": "零基础",
                "core_points": ["安装", "基础语法"],
                "content_direction": "从零开始",
                "tone": "入门教程",
                "search_keywords": ["Python安装", "Python基础"],
            }),
        ]

        outline = self.planner._react_loop("system", "主题：Python入门")

        assert outline.target_audience == "零基础"
        assert self.planner.search_client.search_with_summary.call_count == 1
        assert self.planner.llm.invoke_tool_chat.call_count == 2

    def test_max_rounds_fallback(self):
        """超过最大轮次，兜底强制生成"""
        self.planner.llm = MagicMock()
        self.planner.search_client.search_with_summary.return_value = {
            "results": [], "summary": ""
        }
        # 一直搜索，不生成
        self.planner.llm.invoke_tool_chat.return_value = self._mock_tool_response(
            "web_search", {"query": "关键词"}
        )
        # 兜底的 _call_llm_tool 也 mock
        self.planner._call_llm_tool = MagicMock(return_value=MagicMock(
            target_audience="兜底", core_points=[], content_direction="",
            tone="干货", search_keywords=[]
        ))

        outline = self.planner._react_loop("system", "主题：测试")

        # 搜索了 MAX_REACT_ROUNDS+1 次（4次）后触发兜底
        assert self.planner.search_client.search_with_summary.call_count == 4
        self.planner._call_llm_tool.assert_called_once()

    def test_no_tool_call_fallback(self):
        """LLM 没调任何工具，兜底"""
        self.planner.llm = MagicMock()
        self.planner.llm.invoke_tool_chat.return_value = {
            "role": "assistant", "content": "我不知道", "tool_calls": None
        }
        self.planner._call_llm_tool = MagicMock(return_value=MagicMock(
            target_audience="兜底", core_points=[], content_direction="",
            tone="干货", search_keywords=[]
        ))

        outline = self.planner._react_loop("system", "主题：测试")

        self.planner._call_llm_tool.assert_called_once()
