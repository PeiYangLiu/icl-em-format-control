"""Minimal OpenAI-compatible Responses API client (text and structured multi-turn input)."""

from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request

import config


class ResponsesError(Exception):
    pass


def _responses_url() -> str:
    explicit = os.environ.get("OPENAI_RESPONSES_URL")
    if explicit:
        return explicit.rstrip("/")
    base = os.environ.get("OPENAI_BASE_URL", config.BASE_URL).rstrip("/")
    return f"{base}/responses"


def _api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", config.API_KEY)


def responses_input(
    input_items,
    model: str = "gpt-5.5",
    max_output_tokens: int = 5000,
    retries: int = 6,
) -> str:
    """Generate text from a structured Responses API input sequence."""
    url = _responses_url()
    body = {
        "model": model,
        "input": input_items,
        "max_output_tokens": max_output_tokens,
    }
    headers = {"Content-Type": "application/json"}
    key = _api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"

    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
        )
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=180).read())
            txt = j.get("output_text")
            if txt is not None and txt.strip():
                return txt
            out = []
            for item in j.get("output", []) or []:
                for c in item.get("content", []) or []:
                    if "text" in c:
                        out.append(c["text"])
            joined = "\n".join(out)
            if joined.strip():
                return joined
            last = "empty output_text"
            time.sleep(0.5 + random.uniform(0, 0.5))
        except urllib.error.HTTPError as e:
            body_err = e.read()[:300]
            last = f"HTTP {e.code}: {body_err!r}"
            if e.code in (408, 409, 425, 429, 499) or e.code >= 500:
                time.sleep(min(45, 2 ** attempt) + random.uniform(0, 1.5))
                continue
            raise ResponsesError(last)
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(min(45, 2 ** attempt) + random.uniform(0, 1.5))
    raise ResponsesError(f"Responses API call failed after {retries} retries: {last}")


def responses_text(
    prompt: str,
    model: str = "gpt-5.5",
    max_output_tokens: int = 2000,
    retries: int = 8,
) -> str:
    """Generate text from a single prompt via the Responses API."""
    return responses_input(
        [
            {
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            }
        ],
        model=model,
        max_output_tokens=max_output_tokens,
        retries=retries,
    )
