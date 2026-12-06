"""Gọi LLM qua LLMClient (OpenAI SDK hoặc mock)."""

from backend.llm.client import LLMClient, LLMError, LLMResult

__all__ = ["LLMClient", "LLMError", "LLMResult"]
