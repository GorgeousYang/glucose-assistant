import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests

# Verified 2026 public pricing (CNY per 1M tokens, standard peak rates)
MODEL_PRICING_CNY_PER_1M = {
    "deepseek-flash": {"in": 2.0, "out": 8.0},
    "deepseek-v4-pro": {"in": 9.0, "out": 27.0},
    "deepseek-chat": {"in": 2.0, "out": 8.0},
    "qwen-plus": {"in": 0.8, "out": 2.0},
    "qwen-turbo": {"in": 0.3, "out": 0.6},
    "gpt-4o-mini": {"in": 1.1, "out": 4.4},
}

# Process-wide failover state machine (2 consecutive timeout/5xx -> switch to fallback model)
_FAILOVER_STATE: Dict[str, Any] = {
    "consecutive_failures": 0,
    "active_fallback": False,
    "last_error": "",
}


def reset_failover_state() -> None:
    _FAILOVER_STATE["consecutive_failures"] = 0
    _FAILOVER_STATE["active_fallback"] = False
    _FAILOVER_STATE["last_error"] = ""


def get_failover_state() -> Dict[str, Any]:
    return dict(_FAILOVER_STATE)


@dataclass
class LLMConfig:
    api_key: Optional[str] = None
    base_url: str = "https://api.deepseek.com/v1"
    model: str = "deepseek-flash"
    fallback_model: str = "deepseek-v4-pro"
    temperature: float = 0.2
    timeout_sec: int = 45

    @classmethod
    def from_env(cls) -> "LLMConfig":
        key = os.getenv("GLYCOBRIDGE_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("GLYCOBRIDGE_BASE_URL") or "https://api.deepseek.com/v1"
        model = os.getenv("GLYCOBRIDGE_MODEL") or "deepseek-flash"
        fb = os.getenv("GLYCOBRIDGE_FALLBACK_MODEL") or ("deepseek-flash" if model == "deepseek-v4-pro" else "deepseek-v4-pro")
        return cls(api_key=key, base_url=base_url, model=model, fallback_model=fb)

    @property
    def is_live(self) -> bool:
        return bool(self.api_key and self.api_key.strip())


def estimate_cost_cny(model: str, input_tokens: int, output_tokens: int) -> float:
    p = MODEL_PRICING_CNY_PER_1M.get(model, {"in": 2.0, "out": 8.0})
    cost = (input_tokens * p["in"] + output_tokens * p["out"]) / 1_000_000.0
    return round(cost, 6)


def _single_http_call(
    messages: List[Dict[str, Any]],
    config: LLMConfig,
    model_name: str,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    timeout_override: Optional[int] = None,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    url = config.base_url.rstrip("/") + "/chat/completions"
    headers = {
        "Authorization": f"Bearer {config.api_key.strip()}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": config.temperature,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    t0 = time.perf_counter()
    try:
        resp = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=timeout_override or config.timeout_sec,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code >= 500:
            raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []
        usage = data.get("usage", {})
        in_tok = int(usage.get("prompt_tokens", 0))
        out_tok = int(usage.get("completion_tokens", 0))
        return {
            "ok": True,
            "mode": "live_llm",
            "model": model_name,
            "content": content,
            "tool_calls": tool_calls,
            "raw_message": msg,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "latency_ms": latency_ms,
            "cost_cny": estimate_cost_cny(model_name, in_tok, out_tok),
            "error": None,
            "transient_error": False,
        }
    except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as e:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        status_code = getattr(getattr(e, "response", None), "status_code", None)
        is_transient = isinstance(e, (requests.Timeout, requests.ConnectionError)) or (
            status_code is not None and status_code >= 500
        )
        return {
            "ok": False,
            "mode": "live_llm_error",
            "model": model_name,
            "content": "",
            "tool_calls": [],
            "raw_message": {},
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": latency_ms,
            "cost_cny": 0.0,
            "error": str(e),
            "transient_error": is_transient,
        }
    except Exception as e:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": False,
            "mode": "live_llm_error",
            "model": model_name,
            "content": "",
            "tool_calls": [],
            "raw_message": {},
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": latency_ms,
            "cost_cny": 0.0,
            "error": str(e),
            "transient_error": False,
        }


def call_chat_completion(
    messages: List[Dict[str, Any]],
    config: LLMConfig,
    tools: Optional[List[Dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    timeout_override: Optional[int] = None,
    max_tokens: Optional[int] = None,
    allow_failover: bool = True,
) -> Dict[str, Any]:
    """
    Call an OpenAI-compatible chat completion endpoint with:
    - Native Function Calling (`tools` / `tool_calls`)
    - Latency & token cost accounting
    - Primary/fallback failover state machine (2 consecutive timeout/5xx -> switch to fallback_model)
    """
    if not config.is_live:
        return {
            "ok": False,
            "mode": "api_key_required",
            "model": config.model,
            "content": "",
            "tool_calls": [],
            "raw_message": {},
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": 0.0,
            "cost_cny": 0.0,
            "error": "未配置接口密钥 (API Key)",
            "transient_error": False,
            "failover_used": False,
        }

    primary_model = config.fallback_model if (_FAILOVER_STATE["active_fallback"] and allow_failover) else config.model
    res = _single_http_call(
        messages,
        config,
        model_name=primary_model,
        tools=tools,
        tool_choice=tool_choice,
        timeout_override=timeout_override,
        max_tokens=max_tokens,
    )
    if res["ok"]:
        if primary_model == config.model:
            _FAILOVER_STATE["consecutive_failures"] = 0
        res["failover_used"] = primary_model != config.model
        return res

    # Track consecutive transient errors (timeout / 5xx)
    if res.get("transient_error"):
        _FAILOVER_STATE["consecutive_failures"] += 1
        _FAILOVER_STATE["last_error"] = res["error"]
        if (
            allow_failover
            and _FAILOVER_STATE["consecutive_failures"] >= 2
            and config.fallback_model
            and config.fallback_model != primary_model
        ):
            _FAILOVER_STATE["active_fallback"] = True
            fb_res = _single_http_call(
                messages,
                config,
                model_name=config.fallback_model,
                tools=tools,
                tool_choice=tool_choice,
                timeout_override=timeout_override,
                max_tokens=max_tokens,
            )
            fb_res["failover_used"] = True
            return fb_res

    res["failover_used"] = False
    return res
