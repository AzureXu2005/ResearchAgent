"""Compact model-facing ReAct history without replaying completed tools."""

import hashlib
import json
import re

from agents import OpenAIChatCompletionsModel
from openai import APIStatusError


def _serialize(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _size(text: str) -> tuple[int, int]:
    # A rough estimate for mixed English, Chinese and JSON. This is not
    # the provider's tokenizer; the actual context limit is handled separately.
    return len(text), (len(text.encode("utf-8")) + 2) // 3


def _context_error(exc: APIStatusError) -> bool:
    if exc.status_code not in {400, 413, 422}:
        return False
    if exc.code in {"context_length_exceeded", "context_window_exceeded", "input_too_long"}:
        return True
    return bool(re.search(
        r"context (?:length|window|limit)|maximum context|input (?:is )?too long|"
        r"input tokens?.{0,60}(?:exceed|limit|maximum)|上下文.{0,12}(?:超|限制)",
        str(exc.message), re.IGNORECASE,
    ))


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    return text[:head] + "\n[中间内容已压缩，可按结果编号回读]\n" + text[-(limit - head):]


def _source_references(value) -> list[dict]:
    """Keep exact identifiers and reading progress even if text is shortened."""
    references = []
    fields = (
        "source_id", "document_id", "title", "name", "url", "page", "offset",
        "next_offset", "has_more", "reading_closed", "unread_content", "artifact_id",
    )

    def collect(item):
        if isinstance(item, dict):
            if any(key in item for key in ("source_id", "document_id", "artifact_id")):
                reference = {key: item[key] for key in fields if key in item}
                if reference not in references:
                    references.append(reference)
            for child in item.values():
                collect(child)
        elif isinstance(item, list):
            for child in item:
                collect(child)

    collect(value)
    return references


def _compact_output(output: str, call_id: str, limit: int) -> tuple[str, str]:
    result_id = hashlib.sha256((call_id + "\0" + output).encode()).hexdigest()[:24]
    try:
        envelope = json.loads(output)
    except (ValueError, RecursionError):
        envelope = {}
    if not isinstance(envelope, dict):
        envelope = {}
    texts = []
    references = []
    for part in envelope.get("content", []):
        if not isinstance(part, dict) or not isinstance(part.get("text"), str):
            continue
        text = part["text"]
        texts.append(text)
        try:
            references.extend(_source_references(json.loads(text)))
        except (ValueError, RecursionError):
            pass
    preview = {
        "runtime_compacted": True,
        "result_id": result_id,
        "original_characters": len(output),
        "references": references,
        "preview": _excerpt("\n".join(texts) or output, limit),
        "notice": "该工具已执行。完整返回可用 read_tool_result(result_id, offset) 回读；来源请按编号核实。",
    }
    compacted = {
        "content": [{"type": "text", "text": _serialize(preview)}],
        "is_error": envelope.get("is_error", False),
    }
    if "budget" in envelope:
        compacted["budget"] = envelope["budget"]
    return _serialize(compacted), result_id


class RuntimeContextExceeded(RuntimeError):
    """The provider still rejects the context after bounded compaction."""


class RuntimeContextModel(OpenAIChatCompletionsModel):
    """Limit each outbound request while leaving the SDK's full history intact."""

    def __init__(self, *, request, run_tools, **kwargs):
        super().__init__(**kwargs)
        self._request = request
        self._run_tools = run_tools
        self._chars = max(12000, request.settings.context_budget_chars)
        self._tokens = request.settings.runtime_context_budget_tokens

    def _measure(self, items, fixed: str) -> tuple[int, int]:
        chars, tokens = _size(fixed + _serialize(items))
        return chars, tokens + 12 * len(items) if isinstance(items, list) else tokens + 12

    def _compact(self, items, fixed: str, *, retry: bool = False):
        before = self._measure(items, fixed)
        if not isinstance(items, list) or self._run_tools is None:
            return items, before, before
        if not retry and before[0] <= self._chars and before[1] <= self._tokens:
            return items, before, before

        # Leave headroom for the next observation. On a provider limit error,
        # reduce the actual rejected input further even if our estimate was low.
        ratio = 0.60 if retry else 0.85
        target = (
            min(int(self._chars * ratio), int(before[0] * ratio)),
            min(int(self._tokens * ratio), int(before[1] * ratio)),
        )
        compacted = list(items)
        clarification_calls = {
            item.get("call_id") for item in items
            if isinstance(item, dict) and item.get("type") == "function_call"
            and item.get("name") == "ask_user"
        }
        outputs = [
            index for index, item in enumerate(items)
            if isinstance(item, dict)
            and item.get("type") == "function_call_output"
            and isinstance(item.get("output"), str)
            and item.get("call_id") not in clarification_calls
        ]
        older, recent = outputs[:-2], outputs[-2:]
        after = before
        # Prefer compressing the oldest large results, keeping the most recent
        # observations verbatim unless they too are responsible for the overflow.
        for indices, limit in (
            (older, 3000), (older, 1000), (recent, 6000),
            (older, 300), (recent, 1500), (outputs, 100),
        ):
            for index in indices:
                if after[0] <= target[0] and after[1] <= target[1]:
                    return compacted, before, after
                original = items[index]
                raw = original["output"]
                if len(raw) <= limit:
                    continue
                replacement, result_id = _compact_output(raw, original["call_id"], limit)
                if len(replacement) >= len(compacted[index]["output"]):
                    continue
                self._run_tools.archived_results[result_id] = raw
                compacted[index] = {**original, "output": replacement}
                after = self._measure(compacted, fixed)
        return compacted, before, after

    async def _report(self, before, after, *, retry: bool):
        if before == after:
            return
        queue = self._request.event_queue or self._run_tools.queue
        await queue.put({
            "type": "status",
            "stage": "compression",
            "code": "runtime_context_retry" if retry else "runtime_context_compacted",
            "message": "已压缩本次模型请求中的历史工具结果，完整证据仍可回读",
            "input_characters_before": before[0],
            "input_characters_after": after[0],
            "estimated_input_tokens_before": before[1],
            "estimated_input_tokens_after": after[1],
        })

    async def get_response(
        self, system_instructions, input, model_settings, tools, output_schema,
        handoffs, tracing, **kwargs,
    ):
        fixed = _serialize({
            "instructions": system_instructions,
            "tools": [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.params_json_schema,
                }
                for tool in tools
            ],
        })
        selected, before, after = self._compact(input, fixed)
        await self._report(before, after, retry=False)
        try:
            return await super().get_response(
                system_instructions, selected, model_settings, tools, output_schema,
                handoffs, tracing, **kwargs,
            )
        except APIStatusError as exc:
            if not _context_error(exc):
                raise
            # Retry only the failed model request, never Runner.run or tool calls.
            reduced, _, retry_size = self._compact(input, fixed, retry=True)
            if retry_size[0] >= after[0] and retry_size[1] >= after[1]:
                raise RuntimeContextExceeded("模型上下文超限，已保留研究进度。") from None
            await self._report(after, retry_size, retry=True)
            try:
                response = await super().get_response(
                    system_instructions, reduced, model_settings, tools, output_schema,
                    handoffs, tracing, **kwargs,
                )
            except APIStatusError as retry_error:
                if not _context_error(retry_error):
                    raise
                raise RuntimeContextExceeded("模型上下文压缩后仍超限，已保留研究进度。") from None
            # Retain the accepted smaller budget for the next ReAct turn, so the
            # original SDK history doesn't cause the same provider error again.
            self._chars = min(self._chars, retry_size[0])
            self._tokens = min(self._tokens, retry_size[1])
            return response
