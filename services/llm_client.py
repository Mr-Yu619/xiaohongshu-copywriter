import json
import time
from typing import Generator, Optional, Type

from pydantic import BaseModel
from zhipuai import ZhipuAI

from config import Config


class LLMError(Exception):
    """LLM调用异常"""
    pass


class LLMClient:
    """智谱GLM调用封装"""

    def __init__(self, model: str = None, timeout: int = 60, max_retries: int = 1):
        self.client = ZhipuAI(api_key=Config.ZHIPUAI_API_KEY)
        self.model = model or Config.GLM_MODEL
        self.timeout = timeout
        self.max_retries = max_retries

    def _call_api(self, **kwargs):
        """统一的API调用，带超时和重试"""
        last_error = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    **kwargs,
                    timeout=self.timeout,
                )
                return response
            except Exception as e:
                last_error = e
                if attempt < self.max_retries:
                    time.sleep(2)  # 等待后重试
        raise LLMError(f"API调用失败（已重试{self.max_retries}次）: {last_error}")

    def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """普通调用，返回完整回复文本。"""
        response = self._call_api(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature or Config.LLM_TEMPERATURE,
            max_tokens=max_tokens or Config.LLM_MAX_TOKENS,
            stream=False,
        )
        return response.choices[0].message.content

    def invoke_messages(
        self,
        messages: list[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """多轮对话调用，传入完整的messages列表。"""
        response = self._call_api(
            model=self.model,
            messages=messages,
            temperature=temperature or Config.LLM_TEMPERATURE,
            max_tokens=max_tokens or Config.LLM_MAX_TOKENS,
            stream=False,
        )
        return response.choices[0].message.content

    def invoke_messages_stream(
        self,
        messages: list[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """多轮对话流式调用，逐步 yield 文本片段。"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature or Config.LLM_TEMPERATURE,
                max_tokens=max_tokens or Config.LLM_MAX_TOKENS,
                stream=True,
                timeout=self.timeout,
            )
            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise LLMError(f"流式调用失败: {e}")

    def invoke_tool(
        self,
        system_prompt: str,
        user_prompt: str,
        tool_schema: dict,
        tool_name: str,
        response_model: Type[BaseModel],
        temperature: Optional[float] = None,
    ) -> BaseModel:
        """通过Function Calling调用LLM，返回Pydantic模型实例。"""
        tool = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": tool_schema.get("description", ""),
                "parameters": tool_schema.get("parameters", {}),
            }
        }

        response = self._call_api(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": tool_name}},
            temperature=temperature or Config.LLM_TEMPERATURE,
            max_tokens=Config.LLM_MAX_TOKENS,
            stream=False,
        )

        message = response.choices[0].message
        if message.tool_calls:
            arguments = message.tool_calls[0].function.arguments
            args_dict = json.loads(arguments)
        else:
            args_dict = json.loads(message.content)

        return response_model(**args_dict)

    def invoke_tool_chat(
        self,
        messages: list[dict],
        tools: list[dict],
        max_tokens: Optional[int] = None,
    ) -> dict:
        """
        多轮Function Calling：传入完整 messages + tools，返回 assistant message（dict）。
        用于 ReAct 等需要模型自主选择工具的场景。
        返回值可直接 append 到 messages 列表中继续对话。
        """
        response = self._call_api(
            model=self.model,
            messages=messages,
            tools=tools,
            temperature=Config.LLM_TEMPERATURE,
            max_tokens=max_tokens or Config.LLM_MAX_TOKENS,
            stream=False,
        )
        msg = response.choices[0].message
        result = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }
                for tc in msg.tool_calls
            ]
        return result
