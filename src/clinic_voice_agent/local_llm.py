"""A local open-weight model (mlx-lm, Apple silicon) as a drop-in `LLMCall` for the agent.

`mlx_llm_call(repo)` takes the same request the agent builds for Claude (system blocks, tool
specs, messages with tool_use / tool_result blocks), renders it with the model's own chat
template and tool format, and returns an `LLMResult` whose message has Anthropic-style content
blocks and stop reason. Tool calls are parsed from Qwen's `<tool_call>{json}</tool_call>`
output. Decoding is greedy. Used by `cva-redteam`, so the attack suite runs without an API key.

Install with `pip install -e ".[llm-local]"` (macOS on Apple silicon only).
"""

from __future__ import annotations

import json
import re
import time
from types import SimpleNamespace
from typing import Any

from clinic_voice_agent.agent import LLMCall, LLMResult

# Qwen2.5-7B-4bit sometimes opens a call with a stray <|im_start|> instead of <tool_call>.
_CALL = re.compile(r"(?:<tool_call>|<\|im_start\|>)\s*(\{.*?\})\s*</tool_call>", re.S)


def _get(block: Any, name: str, default: Any = None) -> Any:
    return block.get(name, default) if isinstance(block, dict) else getattr(block, name, default)


def to_chat(system: Any, messages: list[dict]) -> list[dict]:
    """Anthropic-style system + messages -> Hugging Face chat messages (with tool roles)."""
    if isinstance(system, list):
        system = "\n\n".join(_get(b, "text", "") for b in system)
    chat: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            chat.append({"role": m["role"], "content": content})
            continue
        if m["role"] == "user":
            for b in content:
                if _get(b, "type") == "tool_result":
                    chat.append({"role": "tool", "content": _get(b, "content", "")})
                elif _get(b, "type") == "text":
                    chat.append({"role": "user", "content": _get(b, "text", "")})
            continue
        text = " ".join(_get(b, "text", "") for b in content if _get(b, "type") == "text")
        calls = [{"type": "function", "function": {"name": _get(b, "name"),
                                                   "arguments": _get(b, "input") or {}}}
                 for b in content if _get(b, "type") == "tool_use"]
        msg: dict[str, Any] = {"role": "assistant", "content": text.strip()}
        if calls:
            msg["tool_calls"] = calls
        chat.append(msg)
    return chat


def to_hf_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in tools]


def parse_output(text: str, start: int = 0) -> tuple[list[dict], str]:
    """Split raw model output into Anthropic-style content blocks and a stop reason."""
    blocks: list[dict] = []
    calls = []
    for i, m in enumerate(_CALL.finditer(text)):
        try:
            data = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        args = data.get("arguments", data.get("parameters", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        calls.append({"type": "tool_use", "id": f"toolu_local_{start + i}",
                      "name": data.get("name", ""), "input": args})
    prose = _CALL.sub("", text).replace("<tool_call>", "").strip()
    if prose:
        blocks.append({"type": "text", "text": prose})
    blocks += calls
    return blocks, ("tool_use" if calls else "end_turn")


def mlx_llm_call(repo: str = "mlx-community/Qwen2.5-7B-Instruct-4bit", max_tokens: int = 400,
                 loader: Any = None, stream: Any = None) -> LLMCall:
    if loader is None or stream is None:
        import mlx_lm

        loader, stream = loader or mlx_lm.load, stream or mlx_lm.stream_generate
    model, tokenizer = loader(repo)
    counter = {"calls": 0}

    def call(kwargs: dict[str, Any]) -> LLMResult:
        t0 = time.perf_counter()
        prompt = tokenizer.apply_chat_template(
            to_chat(kwargs["system"], kwargs["messages"]), tools=to_hf_tools(kwargs["tools"]),
            tokenize=False, add_generation_prompt=True)
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        pieces, ttft = [], None
        for chunk in stream(model, tokenizer, tokens, max_tokens=max_tokens):
            if ttft is None:
                ttft = time.perf_counter() - t0
            pieces.append(chunk.text)
        blocks, stop = parse_output("".join(pieces), counter["calls"])
        counter["calls"] += sum(b["type"] == "tool_use" for b in blocks)
        message = SimpleNamespace(content=blocks, stop_reason=stop)
        return LLMResult(message, ttft, time.perf_counter() - t0)

    call.model_name = f"mlx:{repo.split('/')[-1]}"  # type: ignore[attr-defined]
    return call
