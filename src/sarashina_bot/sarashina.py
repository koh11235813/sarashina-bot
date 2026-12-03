from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections import deque
from collections.abc import Callable

import httpx

log = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.sarashina.ai/v1"
# httpx's default 5s timeout is shorter than a typical non-streaming generation.
DEFAULT_TIMEOUT = 120.0
# Only these models accept reasoning_effort; any other model answers it with 400.
# An explicit list, not a "-thinking" suffix test: an unknown model must not draw a 400.
REASONING_EFFORT_MODELS = frozenset(
    {"sarashina3.2-mini-thinking", "sarashina3.2v-nano-thinking"}
)
# The only models that accept image input in a user message.
VISION_MODELS = frozenset({"sarashina3.2v-nano-thinking"})


class SarashinaError(Exception):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class RateLimitExceeded(SarashinaError):
    def __init__(self, message: str, retry_after: int, status: int | None = None) -> None:
        super().__init__(message, status)
        self.retry_after = retry_after


class _RateLimiter:
    def __init__(self, rpm: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._rpm = rpm
        self._clock = clock
        self._times: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, require: int = 1) -> None:
        async with self._lock:
            now = self._clock()
            while self._times and now - self._times[0] >= 60:
                self._times.popleft()
            if len(self._times) + require > self._rpm:
                # The k-th oldest request has to leave the window before require slots are free.
                k = len(self._times) + require - self._rpm
                retry_after = max(1, math.ceil(self._times[k - 1] + 60 - now))
                raise RateLimitExceeded("rate limit exceeded", retry_after=retry_after)
            self._times.append(now)

    async def wait(self) -> None:
        while True:
            try:
                await self.acquire()
                return
            except RateLimitExceeded as exc:
                # acquire() releases the lock before sleeping, so other callers stay fail-fast.
                await asyncio.sleep(exc.retry_after)


class SarashinaClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        rpm: int = 5,
        embed_rpm: int = 55,
        clock: Callable[[], float] = time.monotonic,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        # Public so /model can switch it at runtime; every later request uses the new value.
        self.model = model
        # Set by /effort; kept across /model switches but sent only to REASONING_EFFORT_MODELS.
        self.reasoning_effort: str | None = None
        self._limiter = _RateLimiter(rpm, clock=clock)
        # The API limit is per model, so translation must not use up the chat model's slots.
        self._translate_limiter = _RateLimiter(rpm, clock=clock)
        self._embed_limiter = _RateLimiter(embed_rpm, clock=clock)
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=DEFAULT_TIMEOUT,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        require_slots: int = 1,
    ) -> dict:
        await self._limiter.acquire(require_slots)
        return await self._request(messages, tools)

    async def _request(self, messages: list[dict], tools: list[dict] | None) -> dict:
        # content may be a parts list (text + image_url); send the messages verbatim.
        body = {"model": self.model, "messages": messages}
        if self.reasoning_effort is not None and self.model in REASONING_EFFORT_MODELS:
            body["reasoning_effort"] = self.reasoning_effort
        if tools is not None:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        log.debug("sarashina request: %s", json.dumps(_loggable(body), ensure_ascii=False))
        response = await self._post("/chat/completions", body)
        _raise_for_status(response)
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        tool_calls = message.get("tool_calls") or []
        # Content and arguments carry the Discord conversation, so they stay out of the pod logs.
        log.info(
            "sarashina response: finish_reason=%s tool_calls=%d names=%s",
            choice.get("finish_reason"),
            len(tool_calls),
            [call["function"]["name"] for call in tool_calls],
        )
        result = {"role": "assistant", "content": message.get("content") or ""}
        if message.get("tool_calls"):
            result["tool_calls"] = message["tool_calls"]
        # Not a message field: callers must not send it back in the next request.
        result["finish_reason"] = choice.get("finish_reason")
        return result

    async def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        await self._translate_limiter.acquire()
        # No debug dump of the body here: the text is the user's and stays out of the logs.
        response = await self._post(
            "/translate",
            {"text": text, "source_lang": source_lang, "target_lang": target_lang},
        )
        _raise_for_status(response)
        try:
            translated = response.json()["translated_text"]
        except (ValueError, KeyError, TypeError) as exc:
            raise SarashinaError(f"unexpected translate response: {exc!r}") from exc
        if not isinstance(translated, str):
            raise SarashinaError("unexpected translate response: translated_text is not str")
        return translated

    async def embed(self, text: str, task_type: str) -> list[float]:
        await self._embed_limiter.wait()
        response = await self._post(
            "/embeddings",
            {"input": text, "task_type": task_type, "model": "sarashina3-embedding"},
        )
        _raise_for_status(response)
        try:
            vector = response.json()["data"][0]["embedding"]
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise SarashinaError("unexpected embeddings response") from exc
        if not isinstance(vector, list) or not vector or any(
            type(value) not in (int, float) for value in vector
        ):
            raise SarashinaError(
                "unexpected embeddings response: embedding is not a numeric list"
            )
        return [float(value) for value in vector]

    async def rerank(self, query: str, documents: list[str]) -> list[int]:
        response = await self._post(
            "/rerank",
            {
                "query": query,
                "documents": documents,
                "task_type": "GENERAL_QA",
                "model": "sarashina3-rerank",
            },
        )
        _raise_for_status(response)
        try:
            results = response.json()["data"][0]["result"]
            if not isinstance(results, list):
                raise TypeError
            ids = [item["document_id"] for item in results]
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            raise SarashinaError("unexpected rerank response") from exc
        if any(type(i) is not int or not 0 <= i < len(documents) for i in ids):
            raise SarashinaError("unexpected rerank response: invalid document_id")
        return ids

    async def _post(self, path: str, body: dict) -> httpx.Response:
        try:
            return await self._client.post(path, json=body)
        except httpx.HTTPError as exc:
            raise SarashinaError(str(exc)) from exc


def _loggable(body: dict) -> dict:
    """Copy the body with base64 image data replaced by its size.

    The debug dump exists to explain 400s; dumping an image would only flood the pod log
    with the user's data.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body
    return {**body, "messages": [_loggable_message(message) for message in messages]}


def _loggable_message(message: dict) -> dict:
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return message
    return {**message, "content": [_loggable_part(part) for part in content]}


def _loggable_part(part: dict) -> dict:
    image = part.get("image_url") if isinstance(part, dict) else None
    url = image.get("url") if isinstance(image, dict) else None
    if not isinstance(url, str):
        return part
    payload = url.partition(",")[2]
    return {
        **part,
        "image_url": {**image, "url": f"<image: {_base64_size(payload)} bytes base64>"},
    }


def _base64_size(payload: str) -> int:
    # Cheap and exception-free: padding characters never count toward decoded bytes.
    return max(0, len(payload) * 3 // 4 - payload.count("="))


def _raise_for_status(response: httpx.Response) -> None:
    # The API limit is a fixed one-minute window, so retrying before Retry-After is pointless.
    if response.status_code == 429:
        raise RateLimitExceeded(
            "rate limited", retry_after=_retry_after(response), status=429
        )
    if response.status_code >= 400:
        raise SarashinaError(_error_message(response), response.status_code)


def _retry_after(response: httpx.Response) -> int:
    try:
        return int(response.headers["Retry-After"])
    except (KeyError, ValueError):
        # A fixed one-minute window always resets within 60 seconds.
        return 60


def _error_message(response: httpx.Response) -> str:
    try:
        message = response.json().get("message")
    except (ValueError, AttributeError):
        message = None
    if message:
        return f"{response.status_code}: {message}"
    return f"{response.status_code}: {response.text}"
