from __future__ import annotations

import http.client
import json
import time
from typing import Any, Iterator


def parse_sse_line(raw_line: bytes | str) -> dict[str, Any] | None:
    line = raw_line.decode("utf-8", errors="replace").strip() if isinstance(raw_line, bytes) else raw_line.strip()
    if not line or not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        obj = json.loads(payload)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def stream_chat_completion(
    messages: list[dict[str, str]],
    host: str = "127.0.0.1",
    port: int = 8080,
    max_tokens: int = 96,
    temperature: float = 0.0,
    top_p: float = 0.9,
    enable_thinking: bool = False,
    cache_prompt: bool = True,
    timeout_sec: float = 45.0,
) -> Iterator[dict[str, Any]]:
    body_dict: dict[str, Any] = {
        "model": "local-gguf",
        "messages": messages,
        "stream": True,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "cache_prompt": bool(cache_prompt),
        "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        "stream_options": {"include_usage": True},
    }
    if temperature <= 0.0:
        body_dict["seed"] = 42

    payload_bytes = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
    t0 = time.perf_counter()
    first_raw_sec: float | None = None
    first_content_sec: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    content_chunks = 0
    reasoning_chunks = 0
    finish_reason = ""
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}

    conn = http.client.HTTPConnection(host, int(port), timeout=timeout_sec)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=payload_bytes,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"llama-server HTTP {resp.status}: {err_body}")

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            obj = parse_sse_line(raw_line)
            if obj is None:
                continue
            now_t = time.perf_counter()
            if isinstance(obj.get("timings"), dict):
                timings = obj["timings"]
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason"):
                finish_reason = str(ch0["finish_reason"])
            delta = ch0.get("delta") or {}
            rc_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if rc_txt:
                if first_raw_sec is None:
                    first_raw_sec = now_t - t0
                reasoning_chunks += 1
                reasoning_parts.append(str(rc_txt))
                yield {"type": "reasoning", "text": str(rc_txt), "t": now_t}
            c_txt = delta.get("content") or ""
            if c_txt:
                if first_raw_sec is None:
                    first_raw_sec = now_t - t0
                if first_content_sec is None:
                    first_content_sec = now_t - t0
                content_chunks += 1
                content_parts.append(str(c_txt))
                yield {"type": "delta", "text": str(c_txt), "t": now_t}
    finally:
        conn.close()

    total_sec = time.perf_counter() - t0
    yield {
        "type": "done",
        "raw_text": "".join(content_parts),
        "reasoning_text": "".join(reasoning_parts),
        "finish_reason": finish_reason,
        "first_raw_sec": float(first_raw_sec if first_raw_sec is not None else total_sec),
        "first_content_sec": float(first_content_sec if first_content_sec is not None else total_sec),
        "total_sec": float(total_sec),
        "content_chunks": content_chunks,
        "reasoning_chunks": reasoning_chunks,
        "timings": timings,
        "usage": usage,
    }
