from abc import ABC, abstractmethod
from typing import Type

from pydantic import BaseModel

from services.llm_client import LLMClient
from models.schemas import State

# 全局共享的LLM客户端实例
_llm_client = None


def get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


class BaseAgent(ABC):
    """所有Agent的基类"""

    name: str = "BaseAgent"
    description: str = ""

    def __init__(self):
        self.llm = get_llm_client()

    @abstractmethod
    def run(self, state: State) -> None:
        """
        每个Agent的核心执行方法，子类必须实现。
        从state中读取上游数据，原地修改后将结果写回state。
        """
        ...

    def _call_llm(self, system_prompt: str, user_prompt: str, **kwargs) -> str:
        """调用LLM获取文本回复"""
        return self.llm.invoke(system_prompt, user_prompt, **kwargs)

    def _call_llm_tool(
        self,
        system_prompt: str,
        user_prompt: str,
        tool_schema: dict,
        tool_name: str,
        response_model: Type[BaseModel],
    ) -> BaseModel:
        """
        通过Function Calling调用LLM，返回Pydantic模型实例。
        """
        return self.llm.invoke_tool(
            system_prompt, user_prompt, tool_schema, tool_name, response_model
        )
