"""
AWS Bedrock LLM Client — Amazon Bedrock Runtime API.

Supports models such as Claude (Anthropic), Llama (Meta), Titan (Amazon), etc.
Default: global.anthropic.claude-sonnet-5

Setup:
    pip install boto3 python-dotenv
    # Option 1: IAM credentials via environment variables
    export AWS_ACCESS_KEY_ID="..."
    export AWS_SECRET_ACCESS_KEY="..."
    export AWS_DEFAULT_REGION="us-east-1"   # or set in .env / __init__ param

    # Option 2: AWS CLI profile (~/.aws/credentials)
    aws configure
"""

import json
import os
import time
from datetime import datetime, timezone
from hashlib import sha256

from .base import LLMClient, LLMResponse


class BedrockClient(LLMClient):
    """
    Calls Amazon Bedrock Runtime via boto3 (converse API).

    Supported model families (pass model_id accordingly):
      - Anthropic Claude : anthropic.claude-3-5-sonnet-20241022-v2:0
                           anthropic.claude-3-haiku-20240307-v1:0
      - Meta Llama       : meta.llama3-70b-instruct-v1:0
      - Amazon Titan     : amazon.titan-text-express-v1
      - Mistral          : mistral.mistral-large-2402-v1:0

    Credentials resolution order (standard boto3 chain):
      1. AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY env vars (or .env)
      2. ~/.aws/credentials profile
      3. IAM instance/task role (EC2 / ECS / Lambda)
    """

    provider = "bedrock"

    def __init__(
        self,
        model_id: str = "global.anthropic.claude-sonnet-5",
        temperature: float = 0.0,
        max_tokens: int = 4096,
        top_p: float = 0.95,
        region_name: str | None = None,
        technical_retries: int = 2,
        offline: bool = False,
    ):
        try:
            import boto3
        except ImportError:
            raise ImportError("Cài thư viện: pip install boto3 python-dotenv")

        self.model_name = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        self.top_p = top_p
        if not isinstance(technical_retries, int) or technical_retries < 0:
            raise ValueError("technical_retries must be a nonnegative integer")
        self.technical_retries = technical_retries

        region = region_name or os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
        self.region_name = region

        client_kwargs = {"service_name": "bedrock-runtime", "region_name": region}
        try:
            from botocore.config import Config
            client_kwargs["config"] = Config(
                retries={"total_max_attempts": 1, "mode": "standard"}
            )
        except ImportError:
            # Unit tests and minimal environments may provide only a boto3 stub.
            pass
        self._client = None if offline else boto3.client(**client_kwargs)

    @staticmethod
    def _technical_failure(exc: Exception) -> bool:
        code = ""
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            code = str((response.get("Error") or {}).get("Code") or "")
        if code in {
            "ThrottlingException", "ServiceUnavailableException",
            "ModelTimeoutException", "InternalServerException",
        }:
            return True
        return exc.__class__.__name__ in {
            "EndpointConnectionError", "ConnectionClosedError", "ReadTimeoutError"
        }

    def call(self, user_message: str) -> LLMResponse:
        """
        Send user_message to the model using the Bedrock Converse API
        and return a unified LLMResponse.
        """
        request = {
            "modelId": self.model_name,
            "messages": [{"role": "user", "content": [{"text": user_message}]}],
            "inferenceConfig": {
                "maxTokens": self.max_tokens,
                "temperature": self.temperature,
                "topP": self.top_p,
            },
        }
        return self._call_request(request, user_message)

    def call_messages(self, messages) -> LLMResponse:
        """Preserve an upstream baseline's system/user roles verbatim."""
        if not messages or any(m.get("role") not in {"system", "user", "assistant"}
                               or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Expected text chat messages")
        request = {
            "modelId": self.model_name,
            "messages": [{"role": m["role"], "content": [{"text": m["content"]}]}
                         for m in messages if m["role"] != "system"],
            "inferenceConfig": {"maxTokens": self.max_tokens, "temperature": self.temperature,
                                "topP": self.top_p},
        }
        system = [{"text": m["content"]} for m in messages if m["role"] == "system"]
        if system:
            request["system"] = system
        return self._call_request(request, "\n".join(m["content"] for m in messages))

    def _call_request(self, request, user_message):
        if self._client is None:
            raise RuntimeError("Offline Bedrock client: only cached responses are allowed")
        t0 = time.time()
        request_fingerprint = sha256(json.dumps(
            request, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")).hexdigest()
        called_at = datetime.now(timezone.utc).isoformat()
        attempts = 0
        ledger = os.environ.get("REFORMMATCH_BEDROCK_LEDGER")
        if ledger:
            from . import bedrock_limit
        while True:
            attempts += 1
            if ledger:
                reservation = bedrock_limit.reserve(ledger, self.region_name, request, request_fingerprint)
            try:
                response = self._client.converse(**request)
                break
            except Exception as exc:
                if attempts > self.technical_retries or not self._technical_failure(exc):
                    raise
                # Retry transport/provider failures only.  A syntactically valid
                # but poor model answer is returned unchanged and never retried.
                time.sleep(min(2 ** (attempts - 1), 4))

        if ledger:
            bedrock_limit.settle(ledger, reservation, self.model_name, response.get("usage", {}))
        latency = time.time() - t0

        # Extract text from the response
        output_message = response.get("output", {}).get("message", {})
        content_blocks = output_message.get("content", [])
        text = "".join(block.get("text", "") for block in content_blocks)

        # Token usage
        usage = response.get("usage", {})
        in_tokens = usage.get("inputTokens", len(user_message.split()))
        out_tokens = usage.get("outputTokens", len(text.split()))

        return LLMResponse(
            raw_text=text,
            latency_s=latency,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            model_name=self.model_name,
            provider=self.provider,
            stop_reason=response.get("stopReason"),
            provider_region=self.region_name,
            request_parameters={
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "top_p": self.top_p,
                # The base Bedrock Converse inferenceConfig has no seed field.
                "seed_supported": False,
                "seed": None,
                "service_tier": "standard",
                "technical_retry_limit": self.technical_retries,
                "attempts": attempts,
                "request_fingerprint_sha256": request_fingerprint,
                "called_at_utc": called_at,
                "usage_reported": "inputTokens" in usage and "outputTokens" in usage,
            },
        )
