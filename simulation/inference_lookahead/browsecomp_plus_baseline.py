#!/usr/bin/env python3
"""Self-contained DeepSeek-V4-Pro BrowseComp-Plus agentic eval runner.

Only external files read are the API key file and the evaluation JSONL
requested by the caller. The reasoning loop, tools, prompts, BrowseComp-Plus
retrieval services, and judge behavior follow the Search agentic-RL eval setup.

Every private endpoint, credential location and dataset path is a module level
global with a non-routable placeholder default; override it with the matching
environment variable or CLI flag before running.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Proxy hygiene: every service used here is reached without an HTTP proxy.
# ---------------------------------------------------------------------------
for _proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_proxy_key, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

SCRIPT_DIR = Path(__file__).resolve().parent
SEARCH_DIR = SCRIPT_DIR / "search"

# BrowseComp-Plus validation questions (one JSON object per line).
DEFAULT_DATA_FILE = Path(
    os.environ.get("BROWSE_COMP_PLUS_VAL_FILE", "<PATH_TO_BROWSE_COMP_PLUS_VAL_JSONL>")
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "browsecomp_plus_baseline"

# Policy / judge service (OpenAI-compatible).
DEFAULT_MODEL = os.environ.get("POLICY_MODEL", "DeepSeek-V4-Pro")
DEFAULT_API_BASE_URL = os.environ.get("POLICY_BASE_URL", "https://<POLICY_API_HOST>/v1")
DEFAULT_API_KEY = os.environ.get("POLICY_API_KEY", "")
DEFAULT_KEY_FILE = Path(os.environ.get("POLICY_API_KEY_FILE", "<PATH_TO_POLICY_API_KEY_FILE>"))
DEFAULT_KEY_INDEX = int(os.environ.get("POLICY_API_KEY_INDEX", "1"))
DEFAULT_JUDGE_BASE_URL = DEFAULT_API_BASE_URL
DEFAULT_JUDGE_MODEL = DEFAULT_MODEL

# BrowseComp-Plus retrieval services.
DEFAULT_SEARCH_URL = os.environ.get(
    "BROWSE_COMP_PLUS_SEARCH_URL",
    "http://<BROWSE_COMP_PLUS_SEARCH_HOST>:<BROWSE_COMP_PLUS_SEARCH_PORT>",
)
DEFAULT_CONTENT_URL = os.environ.get(
    "BROWSE_COMP_PLUS_CONTENT_URL",
    "http://<BROWSE_COMP_PLUS_CONTENT_HOST>:<BROWSE_COMP_PLUS_CONTENT_PORT>",
)

SYSTEM_PROMPT = (
    "You are a helpful assistant and harmless assistant.\n"
    "Use browser.search, browser.open, and browser.find to gather information "
    "before answering. Cite tool evidence when needed."
    "\nTool usage: call at most one tool in this assistant turn. "
    "If you emit more than one tool call in this assistant turn, only the first "
    "call is executed and the remaining calls are ignored.\n"
    "After the tool result is returned, you may decide whether to call another tool in the next turn."
    "\nFinal answer: once you have enough information, answer the user's question directly. "
    "State the requested answer explicitly instead of only describing the search process."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "browser.search",
            "description": "Searches for information related to a query and displays top N results. Returns a list of search results with titles, URLs, and summaries.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query string"},
                    "topn": {"type": "integer", "description": "Number of results to display", "default": 10},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser.open",
            "description": "Opens a search result by id, a fully qualified URL, or a query that is searched and opened. Use cursor to reopen a previously returned page.",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": ["integer", "string"], "description": "Link id from current page, most recent page id, or fully qualified URL", "default": -1},
                    "cursor": {"type": "integer", "description": "Page cursor to operate on. If not provided, the most recent page is implied", "default": -1},
                    "url": {"type": "string", "description": "Fully qualified URL to open"},
                    "query": {"type": "string", "description": "Textual query or target used when no URL is provided"},
                    "topn": {"type": "integer", "description": "Number of search results to request when opening by query", "default": 5},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser.find",
            "description": "Finds exact matches of a pattern in the current page or a specified page by cursor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "The exact text pattern to search for"},
                    "cursor": {"type": "integer", "description": "Page cursor to search in. If not provided, searches in the current page", "default": -1},
                },
                "required": ["pattern"],
            },
        },
    },
]

VALID_TOOL_NAMES = {str(tool["function"]["name"]) for tool in TOOLS}

TURN_BUDGET_EXHAUSTED_MESSAGE = (
    "\n\n[Turn budget exhausted] You have reached the maximum number of tool-use turns. "
    "Answer the user's question immediately using the information gathered so far. "
    "Do not call any tools."
)

JUDGE_PROMPT = """You are a strict answer grader.

Question:
{task}

Final answer:
{answer}

Ground truth:
{ground_truth}

Judge whether the final answer correctly answers the question given the ground truth. Use exactly one of these three labels:

- correct: the final answer is fully correct or substantively equivalent to the ground truth; minor wording differences are acceptable.
- partially correct: the final answer contains some correct and relevant information, but it is incomplete, partially wrong, or misses an essential part of the ground-truth answer.
- incorrect: the final answer is wrong, irrelevant, contradicts the ground truth, or does not answer the question.

Return only the label: correct, partially correct, or incorrect. Do not explain. Do not think. Do not output anything else.
"""

LABEL_RE = re.compile(r"\b(partially correct|correct|incorrect)\b", re.IGNORECASE)
LABEL_REWARDS = {"correct": 1.0, "partially correct": 0.5, "incorrect": 0.0}
THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.IGNORECASE | re.DOTALL)
FUNCTION_RE = re.compile(r"<function=([\w.-]+)>(.*?)</function>", re.IGNORECASE | re.DOTALL)
PARAMETER_RE = re.compile(r"<parameter=([\w-]+)>(.*?)</parameter>", re.IGNORECASE | re.DOTALL)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


# ---------------------------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------------------------
def _read_body(response: Any) -> bytes:
    try:
        return response.read()
    finally:
        response.close()


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None, timeout: float = 300.0) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    request = urllib.request.Request(
        url,
        data=body,
        headers=request_headers,
        method="POST",
    )
    try:
        response = _NO_PROXY_OPENER.open(request, timeout=timeout)
        status = getattr(response, "status", 200)
        raw = _read_body(response)
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read()
    if not 200 <= status < 300:
        raise RuntimeError(f"POST {url} failed ({status}): {raw[:500]!r}")
    if not raw:
        return {}
    return json.loads(raw.decode("utf-8"))


def _get(url: str, timeout: float = 30.0) -> tuple[int, str]:
    request = urllib.request.Request(url, method="GET")
    try:
        response = _NO_PROXY_OPENER.open(request, timeout=timeout)
        status = getattr(response, "status", 200)
        raw = _read_body(response).decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")
    return status, raw


def auth_headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "api-key": api_key,
    }


def _chat_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
    enable_thinking: bool | None,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = auth_headers(api_key)
    last_error: Exception | None = None

    # If thinking is enabled, first try with the provider field. If the
    # endpoint rejects that field, fall back to a plain OpenAI request.
    attempts = []
    if enable_thinking is not None:
        body = dict(payload)
        body["enable_thinking"] = enable_thinking
        attempts.append(body)
    attempts.append(payload)

    for _attempt_number, body in enumerate(attempts):
        for retry in range(5):
            try:
                return _post_json(url, body, headers=headers, timeout=timeout)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if retry < 4:
                    time.sleep(min(2.0 * (2 ** retry), 12.0))
    raise RuntimeError(f"chat completion failed: {last_error}")


# ---------------------------------------------------------------------------
# Tool-call parsing
# ---------------------------------------------------------------------------
def _decode_json_objects(text: str) -> list[Any]:
    decoder = json.JSONDecoder()
    position = 0
    length = len(text)
    objects: list[Any] = []
    while position < length:
        while position < length and text[position].isspace():
            position += 1
        if position >= length:
            break
        try:
            value, end = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            break
        objects.append(value)
        position = end
    return objects


def _coerce_parameter_value(raw_value: str) -> Any:
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _normalize_arguments(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return {"_raw": arguments}
        return parsed if isinstance(parsed, dict) else {"_raw": arguments}
    return {}


def _make_tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": str(name),
            "arguments": _normalize_arguments(arguments),
        },
    }


def _parse_json_tool_calls(text: str, next_id: int) -> tuple[list[dict[str, Any]], int]:
    objects = _decode_json_objects(text)
    calls: list[dict[str, Any]] = []
    for value in objects:
        if isinstance(value, list):
            objects.extend(value)
            continue
        if not isinstance(value, dict):
            continue
        name = value.get("name") or value.get("function", {}).get("name")
        if not name:
            continue
        arguments = value.get("arguments")
        if arguments is None:
            arguments = value.get("function", {}).get("arguments", {})
        calls.append(_make_tool_call(f"call_{next_id}", name, arguments))
        next_id += 1
    return calls, next_id


def _parse_xml_tool_calls(text: str, next_id: int) -> tuple[list[dict[str, Any]], int]:
    calls: list[dict[str, Any]] = []
    for function_match in FUNCTION_RE.finditer(text):
        name = function_match.group("name")
        arguments: dict[str, Any] = {}
        for parameter_match in PARAMETER_RE.finditer(function_match.group("body")):
            arguments[parameter_match.group("name")] = _coerce_parameter_value(
                parameter_match.group("value")
            )
        calls.append(_make_tool_call(f"call_{next_id}", name, arguments))
        next_id += 1
    return calls, next_id


def _parse_tool_calls(text: str, next_id: int = 1) -> tuple[str, list[dict[str, Any]]]:
    """Parse Qwen/DeepSeek text tool calls and remove them from the text."""
    if not text:
        return "", []

    cleaned = text
    calls: list[dict[str, Any]] = []
    found_wrapped = False

    for match in TOOL_CALL_RE.finditer(text):
        found_wrapped = True
        block = match.group(1)
        parsed, _ = _parse_xml_tool_calls(block, len(calls) + next_id)
        if not parsed:
            parsed, _ = _parse_json_tool_calls(block, len(calls) + next_id)
        calls.extend(parsed)

    if not calls:
        for match in FENCED_JSON_RE.finditer(text):
            parsed, _ = _parse_json_tool_calls(match.group(1), len(calls) + next_id)
            if parsed:
                calls.extend(parsed)
                found_wrapped = True

    if found_wrapped:
        cleaned = TOOL_CALL_RE.sub("", cleaned)
        cleaned = FENCED_JSON_RE.sub("", cleaned)
    elif FUNCTION_RE.search(cleaned):
        parsed, _ = _parse_xml_tool_calls(cleaned, len(calls) + next_id)
        if parsed:
            calls.extend(parsed)
            cleaned = FUNCTION_RE.sub("", cleaned)

    return cleaned.strip(), calls


def _normalize_native_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool_call in tool_calls or []:
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function") or {}
        if not isinstance(function, dict):
            function = {}
        name = function.get("name") or tool_call.get("name")
        if not name:
            continue
        arguments = function.get("arguments", {})
        normalized.append(
            _make_tool_call(
                str(tool_call.get("id") or ""),
                name,
                arguments,
            )
        )
    return normalized


def _strip_thinking_final(content: str, reasoning: str) -> str:
    if content and content.strip():
        answer = content.strip()
    elif reasoning and reasoning.strip():
        answer = reasoning.strip()
    else:
        answer = ""
    answer = THINK_TAG_RE.sub("", answer)
    answer = answer.replace("</think>", "").replace("<think>", "").strip()
    return answer


# ---------------------------------------------------------------------------
# BrowseComp-Plus real retrieval tools
# ---------------------------------------------------------------------------
class SearchClient:
    def __init__(self, base_url: str, content_url: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.content_url = content_url.rstrip("/")
        self.timeout = timeout

    def search(self, query: str, topn: int = 5) -> dict[str, Any]:
        return _post_json(
            f"{self.base_url}/search",
            {"query": query, "topn": topn},
            timeout=self.timeout,
        )

    def get_content(self, url: str) -> dict[str, Any]:
        return _post_json(
            f"{self.content_url}/get_content",
            {"url": url},
            timeout=self.timeout,
        )


class BrowserClient:
    """OpenResearcher-style browser client using real BrowseComp-Plus services."""

    def __init__(self, search_url: str, content_url: str, timeout: float = 120.0):
        self.search = SearchClient(search_url, content_url=content_url, timeout=timeout)
        self._open_pages: dict[str, dict[str, Any]] = {}
        self._page_order: list[str] = []
        self._search_results: list[dict[str, Any]] = []

    def _remember_page(self, key: str, data: dict[str, Any]) -> dict[str, Any]:
        self._open_pages[key] = data
        if key in self._page_order:
            self._page_order.remove(key)
        self._page_order.append(key)
        return data

    def _remember_search_results(self, results: list[dict[str, Any]]) -> None:
        self._search_results = [item for item in results if isinstance(item, dict)]

    def _result_url(self, target: Any) -> str | None:
        if isinstance(target, int):
            index = target
        elif isinstance(target, str) and target.strip().isdigit():
            index = int(target.strip())
        else:
            return None
        if 0 <= index < len(self._search_results):
            url = self._search_results[index].get("url")
            if isinstance(url, str) and url:
                return url
        return None

    def _latest_page(self) -> dict[str, Any] | None:
        if not self._page_order:
            return None
        return self._open_pages.get(self._page_order[-1])

    @staticmethod
    def _page_text(page: dict[str, Any]) -> str:
        if not page:
            return ""
        for key in ("content", "text", "page_content", "body"):
            value = page.get(key)
            if isinstance(value, str) and value.strip():
                return value
        return json.dumps(page, ensure_ascii=False, default=str)

    @staticmethod
    def _find_matches(page_text: str, pattern: str) -> list[dict[str, Any]]:
        if not page_text or not pattern:
            return []
        matches: list[dict[str, Any]] = []
        for line_number, line in enumerate(page_text.splitlines(), start=1):
            if pattern in line:
                matches.append({"line": line_number, "text": line.strip()})
        if matches:
            return matches
        index = page_text.find(pattern)
        if index < 0:
            return []
        start = max(0, index - 120)
        end = min(len(page_text), index + len(pattern) + 120)
        return [{"offset": index, "text": page_text[start:end]}]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "browser.search":
            query = str(arguments.get("query", ""))
            topn = int(arguments.get("topn", 5))
            data = self.search.search(query, topn)
            results = data.get("results", [])
            self._remember_search_results(results)
            lines = [f"Search results for: {query}"]
            for index, item in enumerate(results):
                lines.append(
                    f"【{index}†Doc {item.get('docid', index)}】 "
                    f"{item.get('url', '')}\n{item.get('title', '')}\n{item.get('summary', '')}"
                )
            return "\n\n".join(lines)

        if name == "browser.open":
            target = arguments.get("url")
            if target is None:
                target = arguments.get("id")
            if target is None:
                target = arguments.get("query")
            cursor = arguments.get("cursor")
            if isinstance(cursor, int) and cursor >= 0 and str(cursor) in self._open_pages:
                return json.dumps(self._open_pages[str(cursor)], ensure_ascii=False)
            result_url = self._result_url(target)
            if result_url:
                target = result_url
            elif isinstance(target, int) and str(target) in self._open_pages:
                return json.dumps(self._open_pages[str(target)], ensure_ascii=False)
            if isinstance(target, str) and target.startswith("http"):
                page_cursor = str(len(self._page_order))
                data = self.search.get_content(target)
                data = {**data, "url": target, "cursor": int(page_cursor)}
                self._remember_page(page_cursor, data)
                return json.dumps(data, ensure_ascii=False)
            if isinstance(target, str) and target:
                search_data = self.search.search(target, int(arguments.get("topn", 5)))
                results = search_data.get("results", [])
                self._remember_search_results(results)
                if results:
                    first = results[0]
                    url = first.get("url")
                    if url:
                        page_cursor = str(len(self._page_order))
                        data = self.search.get_content(url)
                        data = {**data, "url": url, "cursor": int(page_cursor)}
                        self._remember_page(page_cursor, data)
                        return json.dumps(data, ensure_ascii=False)
                return json.dumps(search_data, ensure_ascii=False)
            latest = self._latest_page()
            if latest is not None:
                return json.dumps(latest, ensure_ascii=False)
            return json.dumps(
                {"error": "browser.open requires a URL, query, or cached page id in this environment"},
                ensure_ascii=False,
            )

        if name == "browser.find":
            cursor = arguments.get("cursor")
            page = None
            if isinstance(cursor, int) and cursor >= 0:
                page = self._open_pages.get(str(cursor))
            if page is None:
                page = self._latest_page()
            if page is None:
                return json.dumps(
                    {"error": "browser.find requires an active page in the full OpenResearcher environment"},
                    ensure_ascii=False,
                )
            pattern = str(arguments.get("pattern", ""))
            matches = self._find_matches(self._page_text(page), pattern)
            return json.dumps({"pattern": pattern, "matches": matches}, ensure_ascii=False)

        return json.dumps({"error": f"unknown tool: {name}"}, ensure_ascii=False)


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------
def _substring_reward(task: str, answer: str, ground_truth: str) -> tuple[float, str, str]:
    matched = bool(ground_truth and ground_truth.lower() in answer.lower())
    label = "correct" if matched else "incorrect"
    return (1.0 if matched else 0.0), label, "substring_match" if matched else "substring_miss"


def judge_answer(
    task: str,
    answer: str,
    ground_truth: str,
    *,
    base_url: str,
    model: str,
    api_key: str,
    max_tokens: int,
    timeout: float = 300.0,
) -> dict[str, Any]:
    if not task or not answer or not ground_truth:
        return {
            "judge_label": "",
            "judge_reward": 0.0,
            "judge_raw_output": "missing question/final_answer/ground_truth",
            "judge_base_url": "",
            "judge_used": False,
            "judge_error": "missing fields",
        }

    base_urls = [item.strip() for item in str(base_url).split(",") if item.strip()]
    prompt = JUDGE_PROMPT.format(task=task, answer=answer, ground_truth=ground_truth)
    last_error = ""

    for attempt in range(3):
        current_base_url = base_urls[attempt % len(base_urls)]
        try:
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": int(max_tokens),
                "enable_thinking": False,
            }
            response = _post_json(
                f"{current_base_url.rstrip('/')}/chat/completions",
                payload,
                headers=auth_headers(api_key) if api_key and api_key != "EMPTY" else {},
                timeout=timeout,
            )
            choices = response.get("choices") or []
            if not choices:
                raise RuntimeError("judge returned no choices")
            raw = (choices[0].get("message") or {}).get("content") or ""
            match = LABEL_RE.search(raw)
            if match:
                label = match.group(1).strip().lower()
                return {
                    "judge_label": label,
                    "judge_reward": LABEL_REWARDS.get(label, 0.0),
                    "judge_raw_output": raw,
                    "judge_base_url": current_base_url,
                    "judge_used": True,
                    "judge_error": "",
                }
            last_error = f"unparseable judge output: {raw[:200]!r}"
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
        if attempt < 2:
            time.sleep(1.0 + attempt)

    reward, label, detail = _substring_reward(task, answer, ground_truth)
    return {
        "judge_label": label,
        "judge_reward": reward,
        "judge_raw_output": "",
        "judge_base_url": "",
        "judge_used": False,
        "judge_error": last_error or detail,
    }


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def _as_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False)


def run_agent(
    *,
    prompt: list[dict[str, Any]],
    api_base_url: str,
    api_key: str,
    model: str,
    search_url: str,
    content_url: str,
    max_turns: int,
    max_response_tokens: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool | None,
    timeout: float,
    tool_timeout: float,
) -> dict[str, Any]:
    messages = [dict(item) for item in (prompt or [])]
    if not messages or messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

    browser = BrowserClient(search_url, content_url, timeout=float(tool_timeout))
    turns = 0
    total_tool_calls = 0
    ignored_tool_calls = 0
    multi_tool_turns = 0
    final_turn = False
    final_answer = ""
    tool_call_names: list[str] = []
    last_error = ""

    try:
        while True:
            turns += 1
            tool_choice = "none" if final_turn else "auto"
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "tools": TOOLS,
                "tool_choice": tool_choice,
                "max_tokens": int(max_response_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
            }
            response = _chat_completion(
                api_base_url,
                api_key,
                payload,
                timeout=timeout,
                enable_thinking=enable_thinking,
            )
            choices = response.get("choices") or []
            if not choices:
                raise RuntimeError("model returned no choices")
            choice = choices[0]
            message = choice.get("message") or {}
            content = str(message.get("content") or "")
            reasoning = str(
                message.get("reasoning_content")
                or message.get("reasoning")
                or ""
            )

            try:
                cleaned_content, parsed_calls = _parse_tool_calls(content)
            except Exception:
                cleaned_content = content
                parsed_calls = []

            native_calls = _normalize_native_tool_calls(message.get("tool_calls") or [])
            all_calls = native_calls or parsed_calls
            all_calls = [call for call in all_calls if call.get("function", {}).get("name")]
            turn_call_count = len(all_calls)
            if turn_call_count > 1:
                multi_tool_turns += 1
                ignored_tool_calls += turn_call_count - 1
            selected_calls = all_calls[:1]

            if not selected_calls:
                final_answer = _strip_thinking_final(cleaned_content, reasoning)
                messages.append(
                    {"role": "assistant", "content": final_answer or cleaned_content}
                )
                break

            if final_turn:
                # tool_choice=none was requested but the model still emitted a
                # call. Follow the Search eval behavior: do not execute it and
                # keep the current text as the final answer.
                final_answer = _strip_thinking_final(cleaned_content, reasoning)
                break

            selected = selected_calls[0]
            function = selected.get("function") or {}
            tool_name = str(function.get("name") or "")
            arguments = _normalize_arguments(function.get("arguments", {}))
            call_id = str(selected.get("id") or f"call_{turns}_1")

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": cleaned_content or "",
            }
            assistant_message["tool_calls"] = [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            ]
            messages.append(assistant_message)

            tool_output: str
            try:
                if tool_name not in VALID_TOOL_NAMES:
                    tool_output = json.dumps(
                        {"error": f"invalid tool name: {tool_name}"},
                        ensure_ascii=False,
                    )
                else:
                    tool_output = browser.call_tool(tool_name, arguments)
            except Exception as exc:  # noqa: BLE001
                tool_output = json.dumps(
                    {"error": f"tool execution failed: {type(exc).__name__}: {exc}"},
                    ensure_ascii=False,
                )

            total_tool_calls += 1
            tool_call_names.append(tool_name)
            if turns >= int(max_turns):
                tool_output = f"{tool_output}{TURN_BUDGET_EXHAUSTED_MESSAGE}"
                final_turn = True
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": tool_output,
                }
            )
    except Exception as exc:  # noqa: BLE001
        last_error = f"{type(exc).__name__}: {exc}"
        final_answer = final_answer or ""

    return {
        "final_answer": final_answer,
        "turns": turns,
        "tool_calls": total_tool_calls,
        "tool_call_names": tool_call_names,
        "messages": messages,
        "ignored_tool_calls": ignored_tool_calls,
        "multi_tool_turns": multi_tool_turns,
        "error": last_error,
    }


# ---------------------------------------------------------------------------
# Dataset / output helpers
# ---------------------------------------------------------------------------
def read_api_keys(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"API key file not found: {path}")
    keys = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not keys:
        raise ValueError(f"API key file contains no keys: {path}")
    return keys


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"skipping invalid JSON at {path}:{line_number}: {exc}", file=sys.stderr)
    return records


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _trajectory_path(output_dir: Path, index: int) -> Path:
    return output_dir / "trajectories" / f"{int(index):08d}.json"


def _load_trajectory_records(output_dir: Path) -> list[dict[str, Any]]:
    trajectory_dir = output_dir / "trajectories"
    if not trajectory_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(trajectory_dir.glob("*.json")):
        try:
            records.append(_read_json(path))
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            continue
    records.sort(key=lambda item: int(item.get("index", 0)))
    return records


def load_completed_indices(output_dir: Path) -> set[int]:
    return {
        int(record.get("index", -1))
        for record in _load_trajectory_records(output_dir)
    }


def _sample_metadata(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata") or {}
    return metadata if isinstance(metadata, dict) else {}


def _sample_task(record: dict[str, Any]) -> str:
    metadata = _sample_metadata(record)
    return _as_str(metadata.get("task") or record.get("task") or record.get("question") or "")


def _sample_ground_truth(record: dict[str, Any]) -> str:
    metadata = _sample_metadata(record)
    return _as_str(
        metadata.get("ground_truth")
        or record.get("ground_truth")
        or record.get("label")
        or ""
    )


def _sample_prompt(record: dict[str, Any]) -> list[dict[str, Any]]:
    prompt = record.get("prompt")
    if isinstance(prompt, list):
        return [item for item in prompt if isinstance(item, dict)]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _as_str(prompt)},
    ]


def _sample_index(record: dict[str, Any], fallback: int) -> int:
    metadata = _sample_metadata(record)
    for key in ("data_id", "index"):
        value = metadata.get(key)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return fallback


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-file", type=Path, default=Path(os.environ.get("AGENTIC_RL_EVAL_DATA_PATH", DEFAULT_DATA_FILE)))
    parser.add_argument("--key-file", type=Path, default=Path(os.environ.get("DEEPSEEK_KEY_FILE", DEFAULT_KEY_FILE)))
    parser.add_argument("--key-index", type=int, default=DEFAULT_KEY_INDEX, help="1-based key index in the key file")
    parser.add_argument("--model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))
    parser.add_argument("--api-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL))
    parser.add_argument("--search-url", default=os.environ.get("AGENTIC_RL_EVAL_SEARCH_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_SEARCH_URL", DEFAULT_SEARCH_URL)))
    parser.add_argument("--content-url", default=os.environ.get("AGENTIC_RL_EVAL_CONTENT_URL", os.environ.get("AGENTIC_RL_BROWSECOMP_CONTENT_URL", DEFAULT_CONTENT_URL)))
    parser.add_argument("--judge-base-url", default=os.environ.get("DEEPSEEK_API_BASE_URL", DEFAULT_API_BASE_URL))
    parser.add_argument("--judge-model", default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL))
    parser.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY", os.environ.get("WM_JUDGE_API_KEY", "EMPTY")))
    parser.add_argument("--judge-max-tokens", type=int, default=int(os.environ.get("JUDGE_MAX_TOKENS", os.environ.get("WM_JUDGE_MAX_TOKENS", "4096"))))
    parser.add_argument("--max-turns", type=int, default=int(os.environ.get("DEEPSEEK_MAX_TURNS", "30")))
    parser.add_argument("--max-response-tokens", type=int, default=int(os.environ.get("DEEPSEEK_MAX_RESPONSE_TOKENS", "8192")))
    parser.add_argument("--temperature", type=float, default=float(os.environ.get("DEEPSEEK_TEMPERATURE", "1.0")))
    parser.add_argument("--top-p", type=float, default=float(os.environ.get("DEEPSEEK_TOP_P", "0.95")))
    parser.add_argument("--enable-thinking", action="store_true", help="send enable_thinking=true (default is disabled)")
    parser.add_argument("--concurrency", type=int, default=int(os.environ.get("DEEPSEEK_CONCURRENCY", "8")))
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("DEEPSEEK_TIMEOUT", "300")))
    parser.add_argument("--tool-timeout", type=float, default=float(os.environ.get("DEEPSEEK_TOOL_TIMEOUT", "120")))
    parser.add_argument("--limit", type=int, default=None, help="only run the first N samples")
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("DEEPSEEK_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)))
    parser.add_argument("--resume", action="store_true", help="skip samples already present in judged.jsonl")
    parser.add_argument("--force", action="store_true", help="remove existing output files before running")
    parser.add_argument("--skip-judge", action="store_true", help="generate predictions without calling the judge")
    parser.add_argument("--probe", action="store_true", help="probe model/retrieval services and exit")
    return parser.parse_args()


def _print_no_key_count(keys: list[str]) -> None:
    print(f"loaded {len(keys)} key(s); using key index", flush=True)


def probe_services(args: argparse.Namespace, api_key: str) -> None:
    print("probing model ...", flush=True)
    try:
        response = _chat_completion(
            args.api_base_url,
            api_key,
            {
                "model": args.model,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 4,
                "temperature": 0.0,
            },
            timeout=args.timeout,
            enable_thinking=False if not args.enable_thinking else True,
        )
        content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
        print(f"model OK: {content!r}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"model FAILED: {type(exc).__name__}: {exc}", flush=True)

    for label, url in (("search", args.search_url), ("content", args.content_url)):
        print(f"probing {label} service {url}/health ...", flush=True)
        try:
            status, raw = _get(f"{url.rstrip('/')}/health", timeout=args.tool_timeout)
            print(f"{label} status={status} body={raw[:200]!r}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"{label} FAILED: {type(exc).__name__}: {exc}", flush=True)


def process_sample(
    record: dict[str, Any],
    index: int,
    args: argparse.Namespace,
    api_key: str,
    output_dir: Path,
) -> dict[str, Any]:
    metadata = _sample_metadata(record)
    task = _sample_task(record)
    ground_truth = _sample_ground_truth(record)
    prompt = _sample_prompt(record)

    agent_result = run_agent(
        prompt=prompt,
        api_base_url=args.api_base_url,
        api_key=api_key,
        model=args.model,
        search_url=args.search_url,
        content_url=args.content_url,
        max_turns=args.max_turns,
        max_response_tokens=args.max_response_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        enable_thinking=True if args.enable_thinking else False,
        timeout=args.timeout,
        tool_timeout=args.tool_timeout,
    )

    record_out: dict[str, Any] = {
        "index": index,
        "data_id": metadata.get("data_id", str(index)),
        "source": metadata.get("source", ""),
        "task": task,
        "ground_truth": ground_truth,
        "label": record.get("label", ""),
        "final_answer": agent_result["final_answer"],
        "turns": agent_result["turns"],
        "tool_calls": agent_result["tool_calls"],
        "tool_call_names": agent_result["tool_call_names"],
        "messages": agent_result.get("messages", []),
        "ignored_tool_calls": agent_result["ignored_tool_calls"],
        "multi_tool_turns": agent_result["multi_tool_turns"],
        "error": agent_result["error"],
    }
    _write_json(_trajectory_path(output_dir, index), record_out)

    if args.skip_judge:
        return record_out

    judge = judge_answer(
        task=task,
        answer=agent_result["final_answer"],
        ground_truth=ground_truth,
        base_url=args.judge_base_url,
        model=args.judge_model,
        api_key=args.judge_api_key,
        max_tokens=args.judge_max_tokens,
        timeout=args.timeout,
    )
    judged = {**record_out, **judge}
    _write_json(_trajectory_path(output_dir, index), judged)
    return judged


def main() -> None:
    args = parse_args()
    api_key = DEFAULT_API_KEY
    if not api_key:
        keys = read_api_keys(args.key_file)
        if not 1 <= args.key_index <= len(keys):
            raise SystemExit(f"--key-index {args.key_index} is outside 1..{len(keys)}")
        api_key = keys[args.key_index - 1]
        _print_no_key_count(keys)
    if not args.judge_api_key or args.judge_api_key == "EMPTY":
        args.judge_api_key = api_key

    if args.probe:
        probe_services(args, api_key)
        return

    if not args.data_file.exists():
        raise SystemExit(f"data file not found: {args.data_file}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_dir = output_dir / "trajectories"
    predictions_path = output_dir / "predictions.json"
    judged_path = output_dir / "judged.json"
    metrics_path = output_dir / "metrics.json"

    existing_trajectories = (
        sorted(trajectory_dir.glob("*.json"))
        if trajectory_dir.exists()
        else []
    )
    existing_outputs = [
        path
        for path in (predictions_path, judged_path)
        if path.exists() and path.stat().st_size > 0
    ]
    if (existing_outputs or existing_trajectories) and not args.force and not args.resume:
        raise SystemExit(
            "output files already exist: "
            + ", ".join(
                str(path)
                for path in existing_outputs + [trajectory_dir]
            )
            + ". Use --force to overwrite or --resume to continue."
        )

    if args.force:
        for path in (
            predictions_path,
            judged_path,
            metrics_path,
            output_dir / "predictions.jsonl",
            output_dir / "judged.jsonl",
        ):
            path.unlink(missing_ok=True)
        for path in existing_trajectories:
            path.unlink(missing_ok=True)

    completed_indices = load_completed_indices(output_dir) if args.resume else set()
    if completed_indices:
        print(
            f"resuming; skipping {len(completed_indices)} already saved trajectories",
            flush=True,
        )

    records = read_jsonl(args.data_file)
    if args.limit is not None:
        records = records[: args.limit]
    if not records:
        raise SystemExit("no samples to process")

    pending: list[tuple[int, dict[str, Any]]] = []
    for fallback_index, record in enumerate(records):
        index = _sample_index(record, fallback_index)
        if index in completed_indices:
            continue
        pending.append((index, record))
    print(
        f"total={len(records)} pending={len(pending)} "
        f"max_turns={args.max_turns} search={args.search_url} content={args.content_url}",
        flush=True,
    )

    if not pending:
        print("nothing to do", flush=True)

    completed_records: dict[int, dict[str, Any]] = {}

    if pending:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
            future_to_index = {
                executor.submit(
                    process_sample,
                    record,
                    index,
                    args,
                    api_key,
                    output_dir,
                ): index
                for index, record in pending
            }
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    result = future.result()
                    completed_records[index] = result
                    print(
                        f"[{len(completed_records)}/{len(pending)}] "
                        f"index={index} turns={result.get('turns')} tools={result.get('tool_calls')} "
                        f"judge={result.get('judge_label', '-')}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    error_record = {
                        "index": index,
                        "data_id": _sample_metadata(record).get("data_id", str(index)),
                        "source": _sample_metadata(record).get("source", ""),
                        "task": _sample_task(record),
                        "ground_truth": _sample_ground_truth(record),
                        "label": record.get("label", ""),
                        "final_answer": "",
                        "messages": [],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    _write_json(_trajectory_path(output_dir, index), error_record)
                    completed_records[index] = error_record
                    print(
                        f"[{len(completed_records)}/{len(pending)}] index={index} FAILED: {exc}",
                        flush=True,
                    )

    trajectory_records = _load_trajectory_records(output_dir)
    prediction_records = [
        {
            key: value
            for key, value in record.items()
            if not key.startswith("judge_")
        }
        for record in trajectory_records
    ]
    predictions_path.write_text(
        json.dumps(prediction_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    judged_path.write_text(
        json.dumps(trajectory_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    judged_metrics_records = trajectory_records
    if args.skip_judge:
        judged_metrics_records = [
            {**record, "judge_label": "", "judge_reward": 0.0, "judge_used": False}
            for record in judged_metrics_records
        ]

    total = len(judged_metrics_records)
    failures = sum(1 for item in judged_metrics_records if item.get("error"))
    correct = sum(1 for item in judged_metrics_records if item.get("judge_label") == "correct")
    partial = sum(1 for item in judged_metrics_records if item.get("judge_label") == "partially correct")
    incorrect = sum(1 for item in judged_metrics_records if item.get("judge_label") == "incorrect")
    judge_used = sum(1 for item in judged_metrics_records if item.get("judge_used"))
    total_reward = sum(float(item.get("judge_reward") or 0.0) for item in judged_metrics_records)
    successful = [item for item in judged_metrics_records if item.get("judge_label") == "correct"]
    avg_turns = (sum(int(item.get("turns") or 0) for item in successful) / len(successful)) if successful else 0.0
    avg_tools = (sum(int(item.get("tool_calls") or 0) for item in successful) / len(successful)) if successful else 0.0

    metrics = {
        "model": args.model,
        "data_file": str(args.data_file),
        "total": total,
        "failures": failures,
        "correct": correct,
        "partially_correct": partial,
        "incorrect": incorrect,
        "accuracy": (correct / total) if total else 0.0,
        "partial_credit_mean": (total_reward / total) if total else 0.0,
        "judge_used": judge_used,
        "successful_trajectories": len(successful),
        "average_turns": avg_turns,
        "average_tool_calls": avg_tools,
        "turn_stats_scope": "successful trajectories only (judge_label == 'correct')",
        "search_url": args.search_url,
        "content_url": args.content_url,
        "judge_model": args.judge_model,
        "judge_base_url": args.judge_base_url,
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"predictions: {predictions_path}", flush=True)
    print(f"judged: {judged_path}", flush=True)
    print(f"metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
