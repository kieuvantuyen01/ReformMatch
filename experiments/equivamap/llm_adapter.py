"""LLM adapter cho bước mapping của EquivaMap (bedrock hoặc OpenAI-compatible).

Nguyên tắc:

* **Chọn model, không chọn API.** `--llm bedrock --model openai.gpt-oss-120b-1:0`
  dùng AWS credential đã đăng nhập trên máy (boto3 chain: env → ~/.aws/credentials
  → SSO → IAM role). Không có key nào trong repo.
* **Cache-first**: key = sha256(provider, model, region, temperature, max_tokens,
  top_p, reasoning_effort, prompt, salt). Có cache thì chấm lại/soi lại không tốn
  tiền và không cần gọi lại; đây cũng là artifact để audit.
* **Salt theo attempt**: K lần phải là K lần gọi thật (nếu không, attempt 2..K
  trúng cache và K vô nghĩa).
* Chỉ retry lỗi hạ tầng (throttle/timeout/5xx). Model trả JSON hỏng thì **không**
  retry (giữ đúng hành vi upstream) trừ khi bật `--retry-bad-json`.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

PROVIDERS = ("bedrock", "openrouter", "openai", "vllm")

# Giá Bedrock Standard (US), USD / 1M token. Chỉ dùng để báo cáo chi phí.
PRICES = {
    "openai.gpt-oss-120b-1:0": (0.1545, 0.6180),
    "openai.gpt-oss-20b-1:0": (0.0721, 0.3090),
    "openai/gpt-oss-120b": (0.1545, 0.6180),
    "openai/gpt-oss-20b": (0.0721, 0.3090),
}

RETRYABLE_BEDROCK = {
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceUnavailableException",
    "ModelTimeoutException",
    "InternalServerException",
    "RequestTimeout",
    "RequestTimeoutException",
    "ModelNotReadyException",
}

_THREAD = threading.local()


class AdaptiveRateLimiter:
    """Giới hạn số request/giây dùng chung cho mọi thread (AIMD).

    Bedrock quota mặc định của nhiều account rất thấp: 6 thread gọi song song là
    ăn `ThrottlingException` liên tục, và retry backoff làm run chậm hơn nhiều so
    với chạy tuần tự. Vì vậy: bắt đầu ở `rps`, mỗi lần bị throttle thì **halve**,
    mỗi lần thành công thì tăng chậm (×1.05) tới `max_rps`.
    """

    def __init__(self, rps: float = 4.0, min_rps: float = 0.25, max_rps: Optional[float] = None):
        self._lock = threading.Lock()
        self._min = max(0.05, float(min_rps))
        self._max = float(max_rps) if max_rps else max(float(rps), 8.0)
        self._rate = min(max(float(rps), self._min), self._max)
        self._next = time.monotonic()
        self.throttles = 0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next - now)
            self._next = max(now, self._next) + 1.0 / self._rate
        if wait:
            time.sleep(wait)

    def on_throttle(self) -> None:
        with self._lock:
            self.throttles += 1
            self._rate = max(self._min, self._rate / 2.0)
            self._next = time.monotonic() + 1.0 / self._rate

    def on_success(self) -> None:
        with self._lock:
            self._rate = min(self._max, self._rate * 1.05)

    def rate(self) -> float:
        with self._lock:
            return round(self._rate, 3)


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    usage: Dict[str, int] = field(default_factory=dict)
    stop_reason: Optional[str] = None
    latency_s: float = 0.0
    attempts: int = 1
    from_cache: bool = False
    request_sha256: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "usage": self.usage,
            "stop_reason": self.stop_reason,
            "latency_s": round(self.latency_s, 3),
            "attempts": self.attempts,
            "from_cache": self.from_cache,
            "request_sha256": self.request_sha256,
        }


class LLMError(RuntimeError):
    pass


def _cache_key(config: Dict[str, Any], prompt: str, salt: str) -> str:
    payload = dict(config)
    payload["prompt"] = prompt
    payload["salt"] = salt
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


class MappingLLM:
    """Một đối tượng dùng chung cho cả run; client nặng được tạo theo thread."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        cache_dir: Optional[Path] = None,
        region: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key_env: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 4096,
        top_p: float = 0.95,
        reasoning_effort: Optional[str] = None,
        timeout_s: float = 60.0,
        max_attempts: int = 3,
        offline: bool = False,
        refresh: bool = False,
        rps: float = 4.0,
        budget_usd: float = 150.0,
    ):
        if provider not in PROVIDERS:
            raise SystemExit(f"--llm phải là một trong {PROVIDERS}, không phải {provider!r}")
        self.provider = provider
        self.model = model
        self.region = region or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        self.api_key_env = api_key_env or ("OPENROUTER_API_KEY" if provider == "openrouter" else "OPENAI_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.max_attempts = max_attempts
        self.budget_usd = budget_usd
        self.offline = offline
        self.refresh = refresh
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.rps = float(rps)
        self.limiter = AdaptiveRateLimiter(float(rps))
        self.calls = 0
        self.cache_hits = 0
        self.input_tokens = 0
        self.output_tokens = 0

    # ------------------------------------------------------------------ #
    def config(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "region": self.region if self.provider == "bedrock" else None,
            "base_url": self.base_url if self.provider != "bedrock" else None,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "reasoning_effort": self.reasoning_effort,
        }

    def cost_usd(self) -> Dict[str, Any]:
        price = PRICES.get(self.model)
        if not price:
            return {"usd": None, "note": f"không có bảng giá cho {self.model}; tự nhân với giá bạn trả"}
        usd = self.input_tokens / 1e6 * price[0] + self.output_tokens / 1e6 * price[1]
        return {"usd": round(usd, 4), "input_per_m": price[0], "output_per_m": price[1]}

    # ------------------------------------------------------------------ #
    def _cache_path(self, key: str) -> Path:
        assert self.cache_dir
        return self.cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> Optional[Dict[str, Any]]:
        if not self.cache_dir or self.refresh:
            return None
        path = self._cache_path(key)
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    def _write_cache(self, key: str, payload: Dict[str, Any]) -> None:
        if not self.cache_dir:
            return
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # tên tmp duy nhất theo thread: nhiều thread có thể cùng ghi một key
        # (ví dụ hai record trùng IR), ghi cùng một file .tmp sẽ hỏng JSON.
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    # ------------------------------------------------------------------ #
    def complete(self, prompt: str, *, salt: str = "") -> LLMResult:
        config = self.config()
        key = _cache_key(config, prompt, salt)
        cached = self._read_cache(key)
        if cached is not None:
            self.cache_hits += 1
            usage = cached.get("usage") or {}
            return LLMResult(
                text=cached.get("text") or "",
                provider=self.provider,
                model=self.model,
                usage=usage,
                stop_reason=cached.get("stop_reason"),
                latency_s=0.0,
                attempts=0,
                from_cache=True,
                request_sha256=key,
            )
        if self.offline:
            raise LLMError(
                f"offline: cache miss cho model {self.model} (key {key[:12]}…). "
                "Smoke test cần cache có sẵn; xem tests/fixtures/equivamap_smoke/."
            )
        price = PRICES.get(self.model)
        if price:
            spent = self.input_tokens / 1e6 * price[0] + self.output_tokens / 1e6 * price[1]
            reservation = len(prompt.encode("utf-8")) / 1e6 * price[0] + self.max_tokens / 1e6 * price[1]
            if spent + reservation > self.budget_usd:
                raise LLMError("run_budget_exhausted; no new request was sent")

        attempts = 0
        started = time.time()
        last_error = None
        while attempts < self.max_attempts:
            attempts += 1
            self.limiter.acquire()
            try:
                if self.provider == "bedrock":
                    text, usage, stop_reason = self._call_bedrock(prompt)
                else:
                    text, usage, stop_reason = self._call_openai(prompt)
                break
            except Exception as exc:  # noqa: BLE001 - phân loại bên dưới
                last_error = exc
                if not self._retryable(exc) or attempts >= self.max_attempts:
                    raise LLMError(f"{type(exc).__name__}: {exc}") from exc
                if self._is_throttle(exc):
                    self.limiter.on_throttle()
                sleep = min(2 ** (attempts - 1), 20) + random.random()
                time.sleep(sleep)
        else:  # pragma: no cover
            raise LLMError(f"hết {self.max_attempts} lần thử: {last_error}")

        latency = time.time() - started
        self.limiter.on_success()
        self.calls += 1
        self.input_tokens += int(usage.get("input_tokens") or 0)
        self.output_tokens += int(usage.get("output_tokens") or 0)
        self._write_cache(
            key,
            {
                "key": key,
                "provider": self.provider,
                "model": self.model,
                "region": self.region if self.provider == "bedrock" else None,
                "base_url": self.base_url or None,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "top_p": self.top_p,
                "reasoning_effort": self.reasoning_effort,
                "salt": salt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "prompt": prompt,
                "prompt_chars": len(prompt),
                "text": text,
                "raw_response": getattr(self, "_last_raw_response", None),
                "usage": usage,
                "stop_reason": stop_reason,
                "latency_s": round(latency, 3),
                "attempts": attempts,
                "called_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        )
        return LLMResult(
            text=text,
            provider=self.provider,
            model=self.model,
            usage=usage,
            stop_reason=stop_reason,
            latency_s=latency,
            attempts=attempts,
            from_cache=False,
            request_sha256=key,
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_throttle(exc: Exception) -> bool:
        code = None
        if hasattr(exc, "response"):
            code = (getattr(exc, "response", {}) or {}).get("Error", {}).get("Code")
        if code in ("ThrottlingException", "TooManyRequestsException"):
            return True
        if getattr(exc, "status_code", None) == 429:
            return True
        text = str(exc).lower()
        return "throttl" in text or "too many requests" in text or "429" in text

    def _retryable(self, exc: Exception) -> bool:
        name = type(exc).__name__
        if name in RETRYABLE_BEDROCK:
            return True
        code = getattr(exc, "response", {}).get("Error", {}).get("Code") if hasattr(exc, "response") else None
        if code in RETRYABLE_BEDROCK:
            return True
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and (status == 429 or status >= 500):
            return True
        text = str(exc).lower()
        return any(token in text for token in ("throttl", "timeout", "timed out", "connection reset", "503", "502"))

    def _bedrock_client(self):
        client = getattr(_THREAD, "bedrock", None)
        if client is None:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as exc:  # pragma: no cover
                raise LLMError("cần `pip install boto3` để dùng Bedrock") from exc
            client = boto3.client(
                "bedrock-runtime",
                region_name=self.region,
                config=Config(
                    read_timeout=self.timeout_s,
                    connect_timeout=15,
                    retries={"max_attempts": 1, "mode": "standard"},
                ),
            )
            _THREAD.bedrock = client
        return client

    def _call_bedrock(self, prompt: str):
        request: Dict[str, Any] = {
            "modelId": self.model,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {
                "maxTokens": self.max_tokens,
                "temperature": self.temperature,
                "topP": self.top_p,
            },
        }
        if self.reasoning_effort:
            request["additionalModelRequestFields"] = {"reasoning_effort": self.reasoning_effort}
        response = self._bedrock_client().converse(**request)
        self._last_raw_response = response
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(block.get("text", "") for block in blocks)
        usage = response.get("usage") or {}
        return (
            text,
            {
                "input_tokens": int(usage.get("inputTokens") or 0),
                "output_tokens": int(usage.get("outputTokens") or 0),
            },
            response.get("stopReason"),
        )

    def _session(self):
        session = getattr(_THREAD, "session", None)
        if session is None:
            import requests

            session = requests.Session()
            _THREAD.session = session
        return session

    def _call_openai(self, prompt: str):
        import requests

        if not self.base_url:
            self.base_url = {
                "openrouter": "https://openrouter.ai/api/v1",
                "openai": "https://api.openai.com/v1",
                "vllm": os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
            }[self.provider].rstrip("/")
        api_key = os.environ.get(self.api_key_env, "")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }
        response = self._session().post(
            f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=self.timeout_s
        )
        if response.status_code != 200:
            raise LLMError(f"HTTP {response.status_code}: {response.text[:300]}")
        body = response.json()
        choice = (body.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        usage = body.get("usage") or {}
        return (
            text,
            {
                "input_tokens": int(usage.get("prompt_tokens") or 0),
                "output_tokens": int(usage.get("completion_tokens") or 0),
            },
            choice.get("finish_reason"),
        )


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    price = PRICES.get(model)
    if not price:
        return None
    return round(input_tokens / 1e6 * price[0] + output_tokens / 1e6 * price[1], 4)


def probe(llm: MappingLLM) -> Dict[str, Any]:
    """Một call rất nhỏ để preflight xác nhận credential + model access."""
    prompt = 'Reply with exactly this JSON and nothing else: {"ok": true}'
    started = time.time()
    try:
        result = llm.complete(prompt, salt="preflight")
        return {
            "ok": True,
            "provider": llm.provider,
            "model": llm.model,
            "region": llm.region if llm.provider == "bedrock" else None,
            "latency_s": round(time.time() - started, 2),
            "stop_reason": result.stop_reason,
            "text_head": result.text[:80].replace("\n", " "),
            "usage": result.usage,
            "from_cache": result.from_cache,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "provider": llm.provider,
            "model": llm.model,
            "region": llm.region if llm.provider == "bedrock" else None,
            "error": f"{type(exc).__name__}: {exc}",
        }
