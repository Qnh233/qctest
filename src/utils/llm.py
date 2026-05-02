"""DashScope qwen-plus 调用封装

提供两个核心函数：
- chat(messages, ...): 通用对话接口，返回字符串
- judge(prompt): 给 LLM 一个 yes/no 问题，返回 bool（用于置信度判定）

对外暴露 LLMError 异常，便于 PocketFlow Node 配合 max_retries 使用。
"""
from __future__ import annotations

import os
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()


class LLMError(RuntimeError):
    """LLM 调用失败"""


_QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen-plus")


def _ensure_api_key() -> str:
    key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not key:
        raise LLMError(
            "DASHSCOPE_API_KEY not set. Copy .env.example to .env and fill your key."
        )
    return key


def chat(
    messages: List[dict],
    *,
    model: Optional[str] = None,
    temperature: float = 0.3,
    max_tokens: int = 1500,
) -> str:
    """通用 chat 接口

    Args:
        messages: OpenAI 风格消息列表 [{"role": "system|user|assistant", "content": "..."}]
        model: 默认 qwen-plus
    Returns:
        助手回复文本（字符串）
    """
    import dashscope
    from dashscope.api_entities.dashscope_response import GenerationResponse

    dashscope.api_key = _ensure_api_key()
    resp: GenerationResponse = dashscope.Generation.call(
        model=model or _QWEN_MODEL,
        messages=messages,
        result_format="message",
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if resp.status_code != 200:
        raise LLMError(f"DashScope error: {resp.code} {resp.message}")
    try:
        return resp.output.choices[0].message.content.strip()
    except (AttributeError, IndexError) as e:
        raise LLMError(f"Unexpected response shape: {resp}") from e


def judge(prompt: str, *, model: Optional[str] = None) -> bool:
    """给 LLM 一个判断题，强制返回 yes/no（容错任意大小写）"""
    sys_msg = (
        "You are a strict yes/no classifier. "
        "Output exactly one word: 'yes' or 'no'. No explanation."
    )
    raw = chat(
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        model=model,
        temperature=0.0,
        max_tokens=4,
    )
    return raw.strip().lower().startswith("y")
