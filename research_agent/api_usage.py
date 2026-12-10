"""Per-run provider usage from actual HTTP attempts and returned token counts."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

import httpx

_current: ContextVar[dict[str, Counter] | None] = ContextVar("api_usage", default=None)


@contextmanager
def collect_api_usage():
    counts = defaultdict(Counter)
    token = _current.set(counts)
    try:
        yield counts
    finally:
        _current.reset(token)


def record_attempt(service: str):
    if (counts := _current.get()) is not None:
        counts[service]["attempts"] += 1


def record_billable_request(service: str):
    if (counts := _current.get()) is not None:
        counts[service]["billable_requests"] += 1


def record_response(service: str, response: httpx.Response, *, tokens: bool = False):
    if (counts := _current.get()) is None:
        return
    row = counts[service]
    row["responses"] += 1
    if not response.is_success:
        return
    row["successes"] += 1
    if not tokens:
        return
    try:
        body = response.json()
        usage = body.get("usage") if isinstance(body, dict) else None
    except ValueError:
        return
    if not isinstance(usage, dict):
        return
    details = usage.get("prompt_tokens_details") or {}
    completion = usage.get("completion_tokens_details") or {}
    metrics = {
        "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens")),
        "output_tokens": usage.get("completion_tokens", usage.get("output_tokens")),
        "cached_input_tokens": usage.get("prompt_cache_hit_tokens"),
        "uncached_input_tokens": usage.get("prompt_cache_miss_tokens"),
        "reasoning_tokens": completion.get("reasoning_tokens") if isinstance(completion, dict) else None,
    }
    if metrics["cached_input_tokens"] is None and isinstance(details, dict):
        metrics["cached_input_tokens"] = details.get("cached_tokens")
    input_tokens = metrics["input_tokens"]
    cached = metrics["cached_input_tokens"]
    if metrics["uncached_input_tokens"] is None and type(input_tokens) is int and type(cached) is int:
        metrics["uncached_input_tokens"] = max(0, input_tokens - cached)
    if type(cached) is int:
        row["responses_with_cache_usage"] += 1
    row["responses_with_usage"] += 1
    for key, value in metrics.items():
        if type(value) is int and value >= 0:
            row[key] += value


def chat_usage_hooks(service: str) -> dict:
    if _current.get() is None:
        return {}

    async def request_hook(request):
        record_attempt(service)

    async def response_hook(response):
        if response.is_success:
            await response.aread()
        record_response(service, response, tokens=True)

    return {"request": [request_hook], "response": [response_hook]}
