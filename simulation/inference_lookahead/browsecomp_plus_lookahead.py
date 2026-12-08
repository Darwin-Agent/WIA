#!/usr/bin/env python3
"""Self-contained world-model-enhanced DeepSeek-V4-Pro BrowseComp-Plus runner.

The policy agent follows the same OpenAI-style browser loop as the
non-world-model baseline. At each reasoning step, the policy is sampled
multiple times. A world model predicts observations for tool candidates, a
selector chooses one candidate, and only that selected candidate is executed
against the real BrowseComp-Plus service. The policy transcript receives only
the selected real observation; candidate predictions are recorded separately.

Every private endpoint, credential location and dataset path is a module level
global with a non-routable placeholder default; override it with the matching
environment variable or CLI flag before running.
"""

from __future__ import annotations

import argparse
import json
import os
import random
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

WORLD_MODEL_DOMAIN_CONFIG_PATH = SEARCH_DIR / "world_model_domain_config.json"
WORLD_MODEL_TOOL_DESIGNS_PATH = SEARCH_DIR / "world_model_tool_designs.json"

# BrowseComp-Plus validation questions (one JSON object per line).
DEFAULT_DATA_FILE = Path(
    os.environ.get("BROWSE_COMP_PLUS_VAL_FILE", "<PATH_TO_BROWSE_COMP_PLUS_VAL_JSONL>")
)
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "outputs" / "browsecomp_plus_world_model"

# Policy / selector / judge service (OpenAI-compatible).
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

# Shared history window for world-model prediction and selector context.
# One agent round is one selected real action and is represented by two
# messages in the raw policy transcript (assistant tool-call + tool result).
HISTORY_NUM_ROUNDS = 5
MESSAGES_PER_ROUND = 2
HISTORY_NUM_REAL_ACTIONS = HISTORY_NUM_ROUNDS
HISTORY_NUM_MESSAGES = HISTORY_NUM_ROUNDS * MESSAGES_PER_ROUND

# World model service (OpenAI-compatible, comma-separated base URL list).
DEFAULT_WORLD_MODEL_BASE_URLS = os.environ.get(
    "WORLD_MODEL_BASE_URLS", "http://<WORLD_MODEL_HOST>:<WORLD_MODEL_PORT>/v1"
)
DEFAULT_WORLD_MODEL_MODEL = os.environ.get("WORLD_MODEL_MODEL", "WIA-WM-35B-A3B")

# Number of independent policy samples per reasoning step.
NUM_POLICY_SAMPLES = 3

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
SUB_TOOL_NAMES = {"search", "open", "read", "find"}

SUB_TOOL_DEFS = {
    "search": {
        "browser_name": "browser.search",
        "description": "Search the web/retrieval index for relevant documents.",
        "parameters": {
            "query": "textual search query",
            "topn": "number of results to request",
        },
    },
    "open": {
        "browser_name": "browser.open",
        "description": "Open a search result, URL, or query result.",
        "parameters": {
            "url": "fully qualified URL to open",
            "id": "search-result id or cached page id",
            "query": "textual query when no URL is provided",
            "cursor": "cached page cursor",
            "topn": "number of results when opening by query",
        },
    },
    "read": {
        "browser_name": "browser.open",
        "description": "Read the content of a URL or cached page.",
        "parameters": {
            "url": "fully qualified URL to read",
            "id": "search-result id or cached page id",
            "query": "textual query when no URL is provided",
            "cursor": "cached page cursor",
        },
    },
    "find": {
        "browser_name": "browser.find",
        "description": "Find exact matches of a pattern in the current page or cached page.",
        "parameters": {
            "pattern": "exact text pattern to find",
            "cursor": "cached page cursor",
        },
    },
}

WORLD_MODEL_SYSTEM_PROMPT = (
    "You are a state-transition world model for a web search and browsing "
    "environment exposing `search`, `open`, `read`, and `find` actions.\n"
    "Given the goal, prior real observations, and one current action, predict the "
    "single post-action environment observation.\n"
    "Use only the provided real history. Do not use imagined or fabricated "
    "predicted observations from earlier candidates.\n"
    "Output only one `###[Observation]` message. Do not output reasoning, "
    "plans, additional actions, code fences, dataset names, or the final answer."
)

SELECTOR_SYSTEM_PROMPT = (
    "You are an expert next-step selector for a web-research agent.\n"
    "You are given the original question, a short history of real executed "
    "actions and real observations, and several candidate next steps.\n"
    "Each candidate is either a proposed tool action with a world-model "
    "predicted observation, or a proposed direct answer.\n"
    "Choose the single candidate that is most likely to produce a correct, "
    "complete final answer with the least risk.\n"
    "Prefer a direct answer only when it is already supported by the real "
    "history. Otherwise prefer the tool action whose predicted observation "
    "best advances the search.\n"
    "Return JSON only with exactly this shape:\n"
    '{"selected_index": <integer>}\n'
    "The integer is the zero-based index of the chosen candidate."
)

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
# World model client and plan helpers
# ---------------------------------------------------------------------------
class WorldModelClient:
    def __init__(
        self,
        base_urls: str,
        model: str,
        api_key: str = "EMPTY",
        max_tokens: int = 4096,
        temperature: float = 0.6,
        top_p: float = 0.95,
        timeout: float = 300.0,
    ):
        self.base_urls = [item.strip() for item in re.split(r"[\s,]+", base_urls or "") if item.strip()]
        if not self.base_urls:
            raise ValueError("world model base URL is empty")
        self.model = model
        self.api_key = api_key
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.timeout = float(timeout)
        self._cursor = 0
        self.system_prompt = _get_world_model_system_prompt()

    def _next_base_url(self) -> str:
        base_url = self.base_urls[self._cursor % len(self.base_urls)]
        self._cursor += 1
        return base_url.rstrip("/")

    def predict(self, goal: str, history: list[tuple[str, str]], action: dict[str, Any]) -> str:
        full_name = str(action.get("tool_name") or action.get("name") or "")
        if not full_name:
            short_name = str(action.get("tool") or "")
            if short_name:
                full_name = f"browser.{short_name}"
        arguments = action.get("arguments") or {}
        natural_action = _world_model_natural_action(full_name, arguments)
        action_block = _world_model_action_block([natural_action])
        prompt = _build_world_model_prompt(goal, history, action_block)
        base_url = self._next_base_url()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stop": ["<|im_end|>"],
            "stop_token_ids": [248046],
        }
        response = _chat_completion(
            base_url,
            self.api_key,
            payload,
            timeout=self.timeout,
            enable_thinking=None,
        )
        choices = response.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        raw = str(
            message.get("content")
            or message.get("reasoning_content")
            or message.get("reasoning")
            or ""
        )
        return _strip_observation_marker(raw)


def _first_user_text(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        if str(message.get("role") or "") == "user":
            text = _content_text(message.get("content", ""))
            if text.strip():
                return text.strip()
    return ""


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "input_text"}:
                parts.append(str(item.get("text", item.get("content", ""))))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _sub_action_from_tool_call(tool_name: str, arguments: Any) -> dict[str, Any] | None:
    full_name = str(tool_name or "").strip()
    name = full_name.removeprefix("browser.")
    if name not in SUB_TOOL_NAMES:
        return None
    args = _normalize_arguments(arguments)
    if not isinstance(args, dict):
        args = {}
    return {"tool": name, "tool_name": full_name or f"browser.{name}", "arguments": args}


def _format_sub_action(action: dict[str, Any]) -> str:
    if not isinstance(action, dict):
        return json.dumps(action, ensure_ascii=False)
    name = str(action.get("tool") or action.get("name") or "unknown").removeprefix("browser.")
    args = action.get("arguments") or action.get("args") or {}
    if not isinstance(args, dict):
        args = {}
    rendered = ", ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}"
        for key, value in args.items()
    )
    return f"{name}({rendered})"


def _read_world_model_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _load_world_model_config() -> dict[str, Any]:
    config = _read_world_model_json(WORLD_MODEL_DOMAIN_CONFIG_PATH)
    designs = _read_world_model_json(WORLD_MODEL_TOOL_DESIGNS_PATH)
    for key, value in designs.items():
        config[key] = value
    return config


WORLD_MODEL_CONFIG = _load_world_model_config()
_WORLD_MODEL_SYSTEM_PROMPT_CACHE: dict[str, str] = {}


def _world_model_normalize_tool_schemas(tools: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        function = tool.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            description = function.get("description")
            parameters = function.get("parameters")
        elif tool.get("name") is not None:
            name = tool.get("name")
            description = tool.get("description")
            parameters = tool.get("parameters") or tool.get("input_schema") or tool.get("inputSchema")
        else:
            continue
        if name is None:
            continue
        if not isinstance(parameters, dict):
            parameters = {}
        normalized.append(
            {
                "name": str(name),
                "description": str(description or ""),
                "parameters": parameters,
            }
        )
    return normalized


def _world_model_tool_schema_signature(tools: list[dict[str, Any]]) -> str:
    return json.dumps(tools, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _world_model_config_tool_names(config: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for key in ("action_specs", "action_defaults"):
        value = config.get(key)
        if isinstance(value, dict):
            names.update(str(name) for name in value.keys())
    action_semantics = config.get("action_semantics")
    if isinstance(action_semantics, str):
        names.update(re.findall(r"`([^`]+)`", action_semantics))
    return names


def _world_model_generic_system_prompt(tool_schemas: list[dict[str, Any]]) -> str:
    names = sorted(str(tool.get("name") or "") for tool in tool_schemas if tool.get("name"))
    tool_list = ", ".join(f"`{name}`" for name in names) if names else "the supplied tools"
    return (
        f"Role: You are a state-transition world model for an environment that exposes {tool_list}. "
        "Given the goal, latest observation, current action, and prior turns, apply the recorded "
        "action exactly once and predict the next observation.\n\n"
        "Action: Interpret the current `###[Action]` according to the complete tool schema in the "
        "Action Reference. Preserve parameter names, values, references, IDs, and structured payloads "
        "exactly as they are defined there.\n\n"
        "State: Carry forward all state implied by the supplied tool schemas, descriptions, and prior "
        "observations. Inspection actions are read-only; successful state-changing actions persist; "
        "failed or rejected actions do not silently modify state.\n\n"
        "Output: Return exactly one `###[Observation]` message in the native observation format of the "
        "supplied tools. Do not output reasoning, plans, additional actions, code fences, dataset names, "
        "or the task answer."
    )


def _world_model_json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _world_model_format_call(name: str, args: Any) -> str:
    if args is None or args == {}:
        return f"{name}()"
    if not isinstance(args, dict):
        return f"{name}(arguments={_world_model_json_value(args)})"
    parts = [f"{key}={_world_model_json_value(value)}" for key, value in args.items()]
    return f"{name}(" + ", ".join(parts) + ")"


def _world_model_natural_action(name: str, raw_args: Any) -> str:
    args = _normalize_arguments(raw_args)
    if not isinstance(args, dict):
        args = {}

    defaults = (WORLD_MODEL_CONFIG.get("action_defaults") or {}).get(name, {})
    if isinstance(defaults, dict):
        for key, value in defaults.items():
            args.setdefault(key, value)

    purpose = (WORLD_MODEL_CONFIG.get("action_purposes") or {}).get(name)
    if not purpose:
        lines = [
            f"Use `{name}` to apply the unsupported tool action exactly as recorded.",
            "- This tool is not part of the supported action contract. Preserve the existing "
            "error observation and do not treat it as a successful state transition.",
        ]
    else:
        lines = [
            f"Use `{name}` to {str(purpose).rstrip('.')}.",
            "- This advances the task or changes state.",
        ]

    if args:
        rendered_args = "; ".join(
            f"`{key}`={_world_model_json_value(value)}" for key, value in args.items()
        )
        lines.append(f"- Args: {rendered_args}.")
    else:
        lines.append("- Args: none.")

    lines.extend(["- Call:", "```text", _world_model_format_call(name, args), "```"])
    return "\n".join(lines)


def _world_model_action_block(actions: list[str]) -> str:
    return "###[Action]\n" + "\n\n".join(actions)


def _world_model_strip_sep(text: str) -> str:
    return text[:-1] if text.endswith("\n") else text


def _world_model_format_prompt_with_turn_markers(
    prefix: str,
    selected: list[tuple[str, str]],
    current_action: str,
) -> str:
    first_action = selected[0][0] if selected else current_action
    first_parts = [_world_model_strip_sep(prefix)] if prefix else []
    first_parts.append(_world_model_strip_sep(first_action))
    parts = ["**Turn 1 User**\n" + "\n".join(first_parts)]

    for index, (action, observation) in enumerate(selected):
        if index == 0:
            parts.append("\n**Turn 1 Assistant**\n" + _world_model_strip_sep(observation))
        else:
            turn = index + 1
            parts.append(f"\n**Turn {turn} User**\n" + _world_model_strip_sep(action))
            parts.append(f"\n**Turn {turn} Assistant**\n" + _world_model_strip_sep(observation))

    if selected:
        current_turn = len(selected) + 1
        parts.append(f"\n**Turn {current_turn} User**\n" + _world_model_strip_sep(current_action))
    return "".join(parts)


def _build_world_model_action_reference(tool_schemas: list[dict[str, Any]]) -> str:
    sections: list[str] = []
    for tool in tool_schemas:
        name = str(tool.get("name") or "")
        if not name:
            continue
        purpose = (WORLD_MODEL_CONFIG.get("action_uses") or {}).get(name) or (WORLD_MODEL_CONFIG.get("action_purposes") or {}).get(name)
        if not purpose:
            purpose = "apply the unsupported tool action exactly as recorded"

        action_specs = WORLD_MODEL_CONFIG.get("action_specs") or {}
        action_spec = action_specs.get(name) or {}
        params = tool.get("parameters") or {}
        properties = params.get("properties") or {}

        schema_required = params.get("required") or []
        if isinstance(schema_required, str):
            schema_required = [schema_required]
        schema_properties = list(properties.keys())

        if action_spec:
            spec_optional = action_spec.get("optional") or []
            if isinstance(spec_optional, str):
                spec_optional = [spec_optional]
            required = list(dict.fromkeys(str(key) for key in schema_required))
            optional = list(
                dict.fromkeys(
                    str(key) for key in [*spec_optional, *schema_properties] if str(key) not in set(required)
                )
            )
        else:
            required = list(dict.fromkeys(str(key) for key in schema_required))
            optional = list(
                dict.fromkeys(
                    str(key) for key in schema_properties if str(key) not in set(required)
                )
            )

        required_text = ", ".join(f"`{key}`" for key in required) if required else "none"
        optional_text = ", ".join(f"`{key}`" for key in optional) if optional else "none"
        lines = [
            f"### `{name}`",
            f"- Use: {str(purpose).rstrip('.')}.",
            f"- Required: {required_text}",
            f"- Optional: {optional_text}",
        ]
        defaults = dict((WORLD_MODEL_CONFIG.get("action_defaults") or {}).get(name, {}) or {})
        if defaults:
            rendered_defaults = ", ".join(
                f"``{key}` defaults to `{_world_model_json_value(value)}` when omitted`"
                for key, value in defaults.items()
            )
            lines.append(f"- Defaults: {rendered_defaults}")
        else:
            lines.append("- Defaults: none")

        parameter_keys = list(dict.fromkeys([*required, *optional]))
        if parameter_keys:
            lines.append("- Parameters:")
            for key in parameter_keys:
                desc = (WORLD_MODEL_CONFIG.get("parameter_purposes") or {}).get(key, "")
                if not desc:
                    spec = properties.get(key, {}) if isinstance(properties, dict) else {}
                    if isinstance(spec, dict):
                        desc = str(spec.get("description") or "")
                if not desc:
                    desc = "parameter"
                lines.append(f"  - `{key}`={desc}")

        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _get_world_model_system_prompt() -> str:
    schemas = _world_model_normalize_tool_schemas(TOOLS)
    signature = _world_model_tool_schema_signature(schemas)
    cached = _WORLD_MODEL_SYSTEM_PROMPT_CACHE.get(signature)
    if cached is not None:
        return cached

    variants = WORLD_MODEL_CONFIG.get("system_prompt_variants") or [None]
    templates = [item for item in variants if item]
    config_tool_names = _world_model_config_tool_names(WORLD_MODEL_CONFIG)
    tool_names = {str(tool.get("name") or "") for tool in schemas if tool.get("name")}
    use_domain_template = bool(templates) and (
        not config_tool_names or tool_names.issubset(config_tool_names)
    )
    if use_domain_template:
        template = random.choice(templates)
        system = template.format(
            domain_label=str(WORLD_MODEL_CONFIG.get("domain_label", WORLD_MODEL_CONFIG.get("domain", "search"))).rstrip("."),
            action_semantics=str(WORLD_MODEL_CONFIG.get("action_semantics", "apply the recorded action exactly once.")),
            state_desc=str(WORLD_MODEL_CONFIG.get("state_desc", "preserve relevant state")).rstrip("."),
            observation_style=str(WORLD_MODEL_CONFIG.get("observation_style", "environment-native text")).rstrip("."),
        )
    else:
        system = _world_model_generic_system_prompt(schemas)

    reference = _build_world_model_action_reference(schemas)
    if reference:
        system = system.rstrip() + "\n\n## Action Reference\n\n" + reference
    _WORLD_MODEL_SYSTEM_PROMPT_CACHE[signature] = system
    return system


def _extract_world_model_turns(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if str(message.get("role") or "") != "assistant":
            index += 1
            continue

        calls = _normalize_native_tool_calls(message.get("tool_calls") or [])
        if not calls:
            index += 1
            continue

        call = calls[0]
        function = call.get("function") or {}
        tool_name = str(function.get("name") or "")
        arguments = _normalize_arguments(function.get("arguments", {}))
        action = _sub_action_from_tool_call(tool_name, arguments)

        observation = ""
        if index + 1 < len(messages) and str(messages[index + 1].get("role") or "") == "tool":
            observation = _content_text(messages[index + 1].get("content", ""))
            index += 1

        if action is not None and observation.strip():
            full_name = str(action.get("tool_name") or tool_name or f"browser.{action.get('tool')}")
            natural_action = _world_model_natural_action(full_name, arguments)
            action_block = _world_model_action_block([natural_action])
            observation_block = (
                observation
                if observation.startswith("###[Observation]")
                else f"###[Observation]\n{observation}"
            )
            turns.append((action_block, observation_block))
        index += 1
    return turns


def _extract_real_turns(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    index = 0
    while index < len(messages):
        message = messages[index]
        if str(message.get("role") or "") != "assistant":
            index += 1
            continue
        calls = _normalize_native_tool_calls(message.get("tool_calls") or [])
        if not calls:
            index += 1
            continue

        call = calls[0]
        function = call.get("function") or {}
        tool_name = str(function.get("name") or "")
        arguments = _normalize_arguments(function.get("arguments", {}))
        action = _sub_action_from_tool_call(tool_name, arguments)

        observation = ""
        if index + 1 < len(messages) and str(messages[index + 1].get("role") or "") == "tool":
            observation = _content_text(messages[index + 1].get("content", ""))
            index += 1

        if action is not None:
            turns.append((_format_sub_action(action), str(observation)))
        index += 1
    return turns


def _build_world_model_prompt(
    goal: str,
    history: list[tuple[str, str]],
    action_block: str,
) -> str:
    prefix = f"###[Goal]\n{goal}" if goal else ""
    selected = history[-HISTORY_NUM_REAL_ACTIONS:]
    return _world_model_format_prompt_with_turn_markers(prefix, selected, action_block)


def _strip_observation_marker(text: str) -> str:
    raw = (text or "").strip()
    raw = THINK_TAG_RE.sub("", raw).strip()
    if "###[Observation]" in raw:
        raw = raw.split("###[Observation]", 1)[1].strip()
    return raw.strip()


def _execute_real_action(browser: BrowserClient, action: dict[str, Any]) -> str:
    name = str(action.get("tool") or "").removeprefix("browser.")
    arguments = action.get("arguments") or {}
    if not isinstance(arguments, dict):
        arguments = {}
    if name == "search":
        return browser.call_tool("browser.search", arguments)
    if name in {"open", "read"}:
        return browser.call_tool("browser.open", arguments)
    if name == "find":
        return browser.call_tool("browser.find", arguments)
    return json.dumps({"error": f"unsupported sub-action: {name}"}, ensure_ascii=False)


def _selector_context_text(messages: list[dict[str, Any]]) -> str:
    goal = _first_user_text(messages)
    history = _extract_real_turns(messages)

    lines = ["###[Question]", goal or "(none)", ""]
    if history:
        lines.append("###[History]")
        for index, (action_text, observation) in enumerate(
            history[-HISTORY_NUM_REAL_ACTIONS:], start=1
        ):
            lines.append(f"{index}. Action: {action_text}")
            lines.append(f"Observation: {observation[:4000]}")
    return "\n".join(lines)


def _candidate_text(index: int, candidate: dict[str, Any]) -> str:
    kind = str(candidate.get("kind") or "tool")
    think = str(candidate.get("think") or "").strip()
    lines = [f"{index}. Type: {kind}"]
    lines.append(f"Think: {think[:2000] if think else '(none)'}")
    if kind == "answer":
        answer = str(candidate.get("answer") or "").strip()
        lines.append(f"Answer: {answer[:4000] if answer else '(empty)'}")
    else:
        action = candidate.get("action") or {}
        lines.append(f"Action: {_format_sub_action(action)}")
        prediction = str(candidate.get("prediction") or "")
        lines.append(
            f"Predicted observation:\n{prediction[:4000] if prediction else '(no prediction)'}"
        )
    return "\n".join(lines)


def _select_candidate(
    *,
    api_base_url: str,
    api_key: str,
    model: str,
    context_messages: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    timeout: float,
) -> int:
    lines = [
        _selector_context_text(context_messages) or "(none)",
        "",
        "## Candidates",
    ]
    for index, candidate in enumerate(candidates):
        lines.append(_candidate_text(index, candidate))
    lines.append(
        "Choose the single most promising candidate. "
        "Return JSON only with exactly this shape: "
        '{"selected_index": <integer>}.'
    )
    user_content = "\n\n".join(lines)

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SELECTOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": 128,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    response = _chat_completion(
        api_base_url,
        api_key,
        payload,
        timeout=timeout,
        enable_thinking=False,
    )
    choices = response.get("choices") or []
    raw = ""
    if choices:
        message = choices[0].get("message") or {}
        raw = str(message.get("content") or "")
    selected = _parse_selected_index(raw)
    if selected < 0 or selected >= len(candidates):
        selected = 0
    return selected


def _parse_selected_index(raw: str) -> int:
    if not raw:
        return 0
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            for key in ("selected_index", "index", "choice", "selected"):
                if key in data:
                    return int(data[key])
        elif isinstance(data, int):
            return data
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    match = re.search(r'["\']?(?:selected_index|index|choice)["\']?\s*[:=]\s*(\d+)', raw, re.IGNORECASE)
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\b(\d+)\b", raw)
    if numbers:
        return int(numbers[0])
    return 0

# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------
def _as_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False)


def _parse_policy_candidate(message: dict[str, Any]) -> dict[str, Any] | None:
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
    all_calls = [
        call
        for call in all_calls
        if call.get("function", {}).get("name")
    ]
    extra_tool_calls = max(0, len(all_calls) - 1)

    if not all_calls:
        answer = _strip_thinking_final(cleaned_content, reasoning)
        return {
            "kind": "answer",
            "answer": answer or cleaned_content or reasoning,
            "think": reasoning or cleaned_content,
            "content": cleaned_content,
            "extra_tool_calls": extra_tool_calls,
        }

    call = all_calls[0]
    function = call.get("function") or {}
    tool_name = str(function.get("name") or "")
    arguments = _normalize_arguments(function.get("arguments", {}))
    action = _sub_action_from_tool_call(tool_name, arguments)

    if action is None:
        answer = _strip_thinking_final(cleaned_content, reasoning)
        return {
            "kind": "answer",
            "answer": (
                answer
                or cleaned_content
                or reasoning
                or f"invalid tool call: {tool_name}"
            ),
            "think": reasoning or cleaned_content,
            "content": cleaned_content,
            "extra_tool_calls": extra_tool_calls,
        }

    return {
        "kind": "tool",
        "action": action,
        "think": reasoning or cleaned_content,
        "content": cleaned_content,
        "tool_name": tool_name,
        "arguments": arguments,
        "call_id": str(call.get("id") or ""),
        "extra_tool_calls": extra_tool_calls,
    }


def _sample_policy_candidates(
    *,
    api_base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tool_choice: str,
    max_response_tokens: int,
    temperature: float,
    top_p: float,
    enable_thinking: bool | None,
    timeout: float,
    num_samples: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for _ in range(int(num_samples)):
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": tool_choice,
            "max_tokens": int(max_response_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
        }
        for sample_attempt in range(3):
            try:
                response = _chat_completion(
                    api_base_url,
                    api_key,
                    payload,
                    timeout=timeout,
                    enable_thinking=enable_thinking,
                )
                choices = response.get("choices") or []
                if not choices:
                    raise RuntimeError("policy model returned no choices")
                message = choices[0].get("message") or {}
                candidate = _parse_policy_candidate(message)
                if candidate is not None:
                    candidates.append(candidate)
                break
            except Exception as exc:  # noqa: BLE001
                if sample_attempt < 2:
                    time.sleep(min(2.0 * (2 ** sample_attempt), 8.0))
                    continue
    return candidates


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
    world_model_base_urls: str,
    world_model_model: str,
    world_model_api_key: str,
    world_model_max_tokens: int,
    world_model_temperature: float,
    world_model_top_p: float,
) -> dict[str, Any]:
    messages = [dict(item) for item in (prompt or [])]
    if not messages or messages[0].get("role") != "system":
        messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})

    browser = BrowserClient(search_url, content_url, timeout=float(tool_timeout))
    world_model = WorldModelClient(
        base_urls=world_model_base_urls,
        model=world_model_model,
        api_key=world_model_api_key,
        max_tokens=world_model_max_tokens,
        temperature=world_model_temperature,
        top_p=world_model_top_p,
        timeout=timeout,
    )

    turns = 0
    total_tool_calls = 0
    total_sub_actions = 0
    world_model_calls = 0
    policy_samples = 0
    ignored_tool_calls = 0
    multi_tool_turns = 0
    final_turn = False
    final_answer = ""
    tool_call_names: list[str] = []
    branches: list[dict[str, Any]] = []
    main_trace: list[dict[str, Any]] = []
    last_error = ""

    try:
        while True:
            turns += 1
            tool_choice = "none" if final_turn else "auto"
            num_samples = 1 if final_turn else NUM_POLICY_SAMPLES
            candidates = _sample_policy_candidates(
                api_base_url=api_base_url,
                api_key=api_key,
                model=model,
                messages=messages,
                tool_choice=tool_choice,
                max_response_tokens=max_response_tokens,
                temperature=temperature,
                top_p=top_p,
                enable_thinking=enable_thinking,
                timeout=timeout,
                num_samples=num_samples,
            )
            if not candidates:
                raise RuntimeError("policy produced no parseable candidates")

            policy_samples += len(candidates)
            ignored_tool_calls += sum(
                int(candidate.get("extra_tool_calls") or 0)
                for candidate in candidates
            )
            multi_tool_turns += sum(
                1
                for candidate in candidates
                if int(candidate.get("extra_tool_calls") or 0) > 0
            )

            if final_turn:
                final_candidates = candidates
                for _final_attempt in range(3):
                    candidate = final_candidates[0]
                    if candidate.get("kind") != "answer":
                        candidate["kind"] = "answer"
                        candidate["answer"] = (
                            _strip_thinking_final(
                                str(candidate.get("content") or ""),
                                str(candidate.get("think") or ""),
                            )
                            or candidate.get("content")
                            or candidate.get("think")
                            or ""
                        )
                    final_answer = str(candidate.get("answer") or "").strip()
                    if final_answer or _final_attempt == 2:
                        break
                    final_candidates = _sample_policy_candidates(
                        api_base_url=api_base_url,
                        api_key=api_key,
                        model=model,
                        messages=messages,
                        tool_choice="none",
                        max_response_tokens=max_response_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        enable_thinking=enable_thinking,
                        timeout=timeout,
                        num_samples=1,
                    )
                    policy_samples += len(final_candidates)
                    if not final_candidates:
                        final_candidates = [{"kind": "answer", "answer": "", "think": "", "content": ""}]
                messages.append(
                    {"role": "assistant", "content": final_answer}
                )
                main_trace.append(
                    {
                        "turn": turns,
                        "kind": "answer",
                        "answer": final_answer,
                    }
                )
                break

            history = _extract_world_model_turns(messages)
            goal = _first_user_text(messages)

            branch_candidates: list[dict[str, Any]] = []
            for candidate in candidates:
                snapshot = dict(candidate)
                prediction_error = ""
                if not final_turn and candidate.get("kind") == "tool":
                    try:
                        prediction = world_model.predict(
                            goal,
                            history,
                            candidate["action"],
                        )
                        world_model_calls += 1
                        total_sub_actions += 1
                    except Exception as exc:  # noqa: BLE001
                        prediction = None
                        prediction_error = f"{type(exc).__name__}: {exc}"
                    candidate["prediction"] = prediction
                    candidate["prediction_error"] = prediction_error
                    snapshot["prediction"] = prediction
                    snapshot["prediction_error"] = prediction_error
                else:
                    candidate["prediction"] = None
                    candidate["prediction_error"] = ""
                    snapshot["prediction"] = None
                    snapshot["prediction_error"] = ""
                branch_candidates.append(snapshot)

            try:
                selected_index = _select_candidate(
                    api_base_url=api_base_url,
                    api_key=api_key,
                    model=model,
                    context_messages=messages,
                    candidates=candidates,
                    timeout=timeout,
                )
                selector_error = ""
            except Exception as exc:  # noqa: BLE001
                selected_index = 0
                selector_error = f"{type(exc).__name__}: {exc}"

            selected = candidates[selected_index]
            selected_prediction = selected.get("prediction")

            branches.append(
                {
                    "turn": turns,
                    "selected_index": selected_index,
                    "selector_error": selector_error,
                    "candidates": branch_candidates,
                }
            )

            if selected.get("kind") == "answer":
                final_answer = str(selected.get("answer") or "").strip()
                messages.append(
                    {"role": "assistant", "content": final_answer}
                )
                main_trace.append(
                    {
                        "turn": turns,
                        "kind": "answer",
                        "selected_index": selected_index,
                        "answer": final_answer,
                    }
                )
                break

            tool_name = str(selected.get("tool_name") or "")
            arguments = selected.get("arguments") or {}
            if not isinstance(arguments, dict):
                arguments = {}
            call_id = str(selected.get("call_id") or f"call_{turns}_1")

            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": str(selected.get("content") or ""),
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

            try:
                real_observation = _execute_real_action(
                    browser,
                    selected["action"],
                )
            except Exception as exc:  # noqa: BLE001
                real_observation = json.dumps(
                    {
                        "error": (
                            "selected action execution failed: "
                            f"{type(exc).__name__}: {exc}"
                        )
                    },
                    ensure_ascii=False,
                )

            total_tool_calls += 1
            tool_call_names.append(tool_name)
            main_trace.append(
                {
                    "turn": turns,
                    "kind": "tool",
                    "selected_index": selected_index,
                    "tool": tool_name,
                    "arguments": arguments,
                    "predicted_observation": selected_prediction,
                    "real_observation": real_observation,
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": real_observation,
                }
            )

            if turns >= int(max_turns):
                final_turn = True
    except Exception as exc:  # noqa: BLE001
        last_error = f"{type(exc).__name__}: {exc}"
        final_answer = final_answer or ""

    return {
        "final_answer": final_answer,
        "turns": turns,
        "tool_calls": total_tool_calls,
        "tool_call_names": tool_call_names,
        "messages": messages,
        "sub_actions": total_sub_actions,
        "world_model_calls": world_model_calls,
        "policy_samples": policy_samples,
        "branches": branches,
        "main_trace": main_trace,
        "ignored_tool_calls": ignored_tool_calls,
        "multi_tool_turns": multi_tool_turns,
        "error": last_error,
    }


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
    parser.add_argument("--world-model-base-urls", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_BASE_URL", DEFAULT_WORLD_MODEL_BASE_URLS))
    parser.add_argument("--world-model-model", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_MODEL", DEFAULT_WORLD_MODEL_MODEL))
    parser.add_argument("--world-model-api-key", default=os.environ.get("AGENTIC_RL_WORLD_MODEL_API_KEY", "EMPTY"))
    parser.add_argument("--world-model-max-tokens", type=int, default=int(os.environ.get("AGENTIC_RL_WORLD_MODEL_MAX_TOKENS", "4096")))
    parser.add_argument("--world-model-temperature", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TEMPERATURE", "0.6")))
    parser.add_argument("--world-model-top-p", type=float, default=float(os.environ.get("AGENTIC_RL_WORLD_MODEL_TOP_P", "0.95")))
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
        world_model_base_urls=args.world_model_base_urls,
        world_model_model=args.world_model_model,
        world_model_api_key=args.world_model_api_key,
        world_model_max_tokens=args.world_model_max_tokens,
        world_model_temperature=args.world_model_temperature,
        world_model_top_p=args.world_model_top_p,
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
        "sub_actions": agent_result.get("sub_actions", 0),
        "world_model_calls": agent_result.get("world_model_calls", 0),
        "policy_samples": agent_result.get("policy_samples", 0),
        "branches": agent_result.get("branches", []),
        "main_trace": agent_result.get("main_trace", []),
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
    avg_sub_actions = (sum(int(item.get("sub_actions") or 0) for item in successful) / len(successful)) if successful else 0.0
    total_world_model_calls = sum(int(item.get("world_model_calls") or 0) for item in judged_metrics_records)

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
        "average_sub_actions": avg_sub_actions,
        "turn_stats_scope": "successful trajectories only (judge_label == 'correct')",
        "world_model_calls": total_world_model_calls,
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
