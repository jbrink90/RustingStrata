"""Opt-in OpenAI-compatible Chat Completions client with local token/request budgets."""
from dataclasses import dataclass, field
import ipaddress
import json
import math
import os
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ProviderError(RuntimeError):
    pass


class BudgetExceeded(ProviderError):
    pass


# Standard text-token prices in USD per million, verified against OpenAI's published pricing.
OPENAI_TEXT_PRICING = {
    "gpt-5-mini": {"input": 0.25, "cached_input": 0.025, "output": 2.00},
    "gpt-5-mini-2025-08-07": {"input": 0.25, "cached_input": 0.025, "output": 2.00},
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "gpt-5.4-mini-2026-03-17": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
}


def estimated_usd(model, input_tokens, cached_input_tokens, output_tokens):
    rates = OPENAI_TEXT_PRICING.get(model)
    if rates is None:
        raise ProviderError("no verified OpenAI pricing entry for configured model; refusing hosted request")
    uncached = max(0, input_tokens - cached_input_tokens)
    return (uncached * rates["input"] + cached_input_tokens * rates["cached_input"]
            + output_tokens * rates["output"]) / 1_000_000


def _env_int(env, name, default, lo, hi):
    raw = env.get(name)
    try:
        value = default if raw is None else int(raw)
    except (TypeError, ValueError):
        raise ProviderError(f"{name} must be an integer") from None
    if not lo <= value <= hi:
        raise ProviderError(f"{name} must be between {lo} and {hi}")
    return value


def validate_base_url(raw):
    try:
        parsed = urlsplit(raw)
        if parsed.scheme not in ("https", "http") or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError
        if parsed.query or parsed.fragment:
            raise ValueError
        if parsed.scheme == "http":
            host = parsed.hostname.lower()
            local = host == "localhost"
            try:
                local = local or ipaddress.ip_address(host).is_loopback
            except ValueError:
                pass
            if not local:
                raise ValueError
        return raw.rstrip("/")
    except (ValueError, AttributeError):
        raise ProviderError("AI_TEST_LAB_BASE_URL must be HTTPS (HTTP is allowed only for localhost mock tests)") from None


@dataclass(frozen=True)
class ProviderConfig:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    timeout_seconds: int = 30
    max_requests: int = 4
    max_total_tokens: int = 12000
    max_output_tokens: int = 1024
    completion_token_field: str = "max_completion_tokens"

    @classmethod
    def from_env(cls, allow_hosted, env=None, request_default=4, request_cap=4):
        if not allow_hosted:
            raise ProviderError("hosted model access requires --allow-hosted-api")
        env = os.environ if env is None else env
        key_name = env.get("AI_TEST_LAB_API_KEY_ENV", "OPENAI_API_KEY")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]{0,79}", key_name):
            raise ProviderError("AI_TEST_LAB_API_KEY_ENV must name an uppercase environment variable")
        api_key = env.get(key_name, "")
        if not api_key or "\r" in api_key or "\n" in api_key:
            raise ProviderError(f"hosted access requires credentials in {key_name}")
        base_url = validate_base_url(env.get("AI_TEST_LAB_BASE_URL", "https://api.openai.com/v1"))
        model = env.get("AI_TEST_LAB_MODEL", "").strip()
        if not model or len(model) > 200 or "\n" in model:
            raise ProviderError("AI_TEST_LAB_MODEL must name a configured model")
        timeout = _env_int(env, "AI_TEST_LAB_TIMEOUT_SECONDS", 30, 1, 60)
        max_requests = _env_int(env, "AI_TEST_LAB_MAX_REQUESTS", request_default, 1, request_cap)
        max_total_tokens = _env_int(env, "AI_TEST_LAB_MAX_TOTAL_TOKENS", 12000, 256, 24000)
        max_output_tokens = _env_int(env, "AI_TEST_LAB_MAX_OUTPUT_TOKENS", 1024, 1, 2048)
        token_field = env.get("AI_TEST_LAB_COMPLETION_TOKEN_FIELD", "max_completion_tokens")
        if token_field not in ("max_completion_tokens", "max_tokens"):
            raise ProviderError("AI_TEST_LAB_COMPLETION_TOKEN_FIELD must be max_completion_tokens or max_tokens")
        return cls(base_url, model, api_key, timeout, max_requests, max_total_tokens, max_output_tokens, token_field)


class TokenBudget:
    def __init__(self, max_requests, max_total_tokens, max_output_tokens):
        self.max_requests = max_requests
        self.max_total_tokens = max_total_tokens
        self.max_output_tokens = max_output_tokens
        self.requests = 0
        self.tokens_used = 0
        self.records = []

    def reserve(self, request_bytes):
        if self.requests >= self.max_requests:
            raise BudgetExceeded("hosted request budget exhausted")
        # Conservative, dependency-free preflight estimate. Provider usage, when present, replaces the estimate.
        estimated_input = max(1, math.ceil(request_bytes / 2))
        reserved = estimated_input + self.max_output_tokens
        if self.tokens_used + reserved > self.max_total_tokens:
            raise BudgetExceeded("hosted token budget would be exceeded; request not sent")
        self.requests += 1
        self.tokens_used += reserved
        return {"estimated_input_tokens": estimated_input, "reserved_tokens": reserved}

    def settle(self, reservation, usage):
        if usage and type(usage.get("prompt_tokens")) is int and type(usage.get("completion_tokens")) is int:
            actual = max(0, usage["prompt_tokens"]) + max(0, usage["completion_tokens"])
            self.tokens_used += actual - reservation["reserved_tokens"]
            return actual, "provider"
        return reservation["reserved_tokens"], "reserved_estimate"


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HostedClient:
    def __init__(self, config, opener=None, spend_ceiling_usd=None):
        self.config = config
        self.budget = TokenBudget(config.max_requests, config.max_total_tokens, config.max_output_tokens)
        self.opener = opener or build_opener(_NoRedirect())
        self.spend_ceiling_usd = spend_ceiling_usd
        self.spend_reserved_usd = 0.0

    def _request_body(self, messages, schema_name, schema):
        body = {"model": self.config.model, "messages": messages,
                self.config.completion_token_field: self.config.max_output_tokens,
                "stream": False, "response_format": {"type": "json_schema", "json_schema": {
                    "name": schema_name, "strict": True, "schema": schema}}}
        # GPT-5/GPT-6 reasoning models reject sampling parameters at their default
        # reasoning effort. Preserve their default reasoning behavior by omitting temperature.
        if not re.match(r"^gpt-(?:5|6)(?:[-.]|$)", self.config.model, re.IGNORECASE):
            body["temperature"] = 0
        if self.config.model.lower() == "gpt-6-luna":
            # Keep the small hosted baseline within its completion cap; Luna supports `none`.
            body["reasoning_effort"] = "none"
        return body

    def estimate_request_input_bytes(self, messages, schema_name, schema):
        body = self._request_body(messages, schema_name, schema)
        encoded = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) > 128_000:
            raise ProviderError("hosted request exceeds the 128 KB input limit")
        return len(encoded)

    def estimate_request_usd(self, messages, schema_name, schema):
        """Worst-case text cost using UTF-8 request bytes as a conservative input-token bound."""
        input_upper_bound = self.estimate_request_input_bytes(messages, schema_name, schema)
        return estimated_usd(self.config.model, input_upper_bound, 0, self.config.max_output_tokens)

    def _settle_failed_request(self, reservation, phase):
        committed, source = self.budget.settle(reservation, None)
        self.budget.records.append({"request": self.budget.requests,
            "estimated_input_tokens": reservation["estimated_input_tokens"],
            "tokens_committed": committed, "usage_source": source, "outcome": phase})

    def chat_json(self, messages, schema_name, schema, phase="unspecified"):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", schema_name):
            raise ProviderError("invalid structured-output schema name")
        body = self._request_body(messages, schema_name, schema)
        encoded = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if len(encoded) > 128_000:
            raise ProviderError("hosted request exceeds the 128 KB input limit")
        # One text token cannot encode more UTF-8 bytes than the input itself. Reserve this
        # byte-based upper bound and the full output cap before sending anything.
        request_cost_cap = None
        if self.spend_ceiling_usd is not None:
            request_cost_cap = estimated_usd(self.config.model, len(encoded), 0, self.config.max_output_tokens)
            if self.spend_reserved_usd + request_cost_cap > self.spend_ceiling_usd:
                raise BudgetExceeded("projected hosted spend would exceed the USD ceiling; request not sent")
        reservation = self.budget.reserve(len(encoded))
        if request_cost_cap is not None:
            self.spend_reserved_usd += request_cost_cap
        url = self.config.base_url + "/chat/completions"
        request = Request(url, data=encoded, headers={
            "Authorization": "Bearer " + self.config.api_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }, method="POST")
        started = time.monotonic()
        request_id = None
        returned_model = None
        try:
            with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                raw = response.read(256_001)
                if len(raw) > 256_000:
                    raise ProviderError("hosted response exceeds the 256 KB limit")
                payload = json.loads(raw.decode("utf-8"))
                headers = getattr(response, "headers", {})
                request_id = headers.get("x-request-id") or headers.get("request-id")
                returned_model = payload.get("model") if isinstance(payload, dict) else None
        except HTTPError as exc:
            self._settle_failed_request(reservation, f"http_{exc.code}")
            self.budget.records[-1].update({"phase": phase, "configured_model": self.config.model,
                "returned_model": None, "provider_request_id": exc.headers.get("x-request-id") if exc.headers else None,
                "duration_seconds": round(time.monotonic() - started, 6),
                "preflight_cost_ceiling_usd": request_cost_cap, "estimated_cost_usd": None})
            exc.close()
            # Never include provider response bodies or request headers in error text.
            raise ProviderError(f"hosted provider returned HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError) as exc:
            self._settle_failed_request(reservation, type(exc).__name__)
            self.budget.records[-1].update({"phase": phase, "configured_model": self.config.model,
                "returned_model": returned_model, "provider_request_id": request_id,
                "duration_seconds": round(time.monotonic() - started, 6),
                "preflight_cost_ceiling_usd": request_cost_cap, "estimated_cost_usd": None})
            raise ProviderError(f"hosted provider request failed ({type(exc).__name__})") from None
        except ProviderError:
            self._settle_failed_request(reservation, "response_limit")
            self.budget.records[-1].update({"phase": phase, "configured_model": self.config.model,
                "returned_model": returned_model, "provider_request_id": request_id,
                "duration_seconds": round(time.monotonic() - started, 6),
                "preflight_cost_ceiling_usd": request_cost_cap, "estimated_cost_usd": None})
            raise
        usage = payload.get("usage") if isinstance(payload, dict) else None
        committed, usage_source = self.budget.settle(reservation, usage)
        usage = usage if isinstance(usage, dict) else {}
        input_tokens = usage.get("prompt_tokens") if type(usage.get("prompt_tokens")) is int else None
        output_tokens = usage.get("completion_tokens") if type(usage.get("completion_tokens")) is int else None
        details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        cached_tokens = details.get("cached_tokens") if type(details.get("cached_tokens")) is int else None
        total_tokens = usage.get("total_tokens") if type(usage.get("total_tokens")) is int else None
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        cost = None
        if input_tokens is not None and output_tokens is not None:
            pricing_model = returned_model if returned_model in OPENAI_TEXT_PRICING else self.config.model
            if pricing_model in OPENAI_TEXT_PRICING:
                cached_count = min(input_tokens, cached_tokens or 0)
                cost = estimated_usd(pricing_model, input_tokens, cached_count, output_tokens)
        self.budget.records.append({"request": self.budget.requests, "phase": phase,
            "configured_model": self.config.model, "returned_model": returned_model,
            "provider_request_id": request_id, "duration_seconds": round(time.monotonic() - started, 6),
            "estimated_input_tokens": reservation["estimated_input_tokens"],
            "preflight_cost_ceiling_usd": request_cost_cap,
            "input_tokens": input_tokens, "cached_input_tokens": cached_tokens,
            "output_tokens": output_tokens, "total_tokens": total_tokens,
            "tokens_committed": committed, "usage_source": usage_source,
            "estimated_cost_usd": cost, "outcome": "response_received"})
        try:
            choice = payload["choices"][0]
            message = choice["message"]
            if message.get("refusal"):
                raise ProviderError("hosted provider refused the structured request")
            content = message.get("content")
            if not isinstance(content, str):
                raise ProviderError("hosted provider response has no JSON content")
            parsed = json.loads(content)
        except ProviderError:
            raise
        except (KeyError, IndexError, TypeError, json.JSONDecodeError):
            raise ProviderError("hosted provider returned a malformed structured response") from None
        if not isinstance(parsed, dict):
            raise ProviderError("hosted provider structured response must be an object")
        return parsed

    def budget_report(self):
        return {"requests_used": self.budget.requests, "request_limit": self.budget.max_requests,
                "tokens_used_or_reserved": self.budget.tokens_used, "token_limit": self.budget.max_total_tokens,
                "max_output_tokens_per_request": self.budget.max_output_tokens,
                "spend_ceiling_usd": self.spend_ceiling_usd,
                "preflight_spend_reserved_usd": self.spend_reserved_usd,
                "calls": list(self.budget.records)}
