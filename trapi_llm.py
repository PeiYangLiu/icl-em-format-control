"""TRAPI Responses API client for Kimi/Grok/Qwen model-family checks."""

from __future__ import annotations

import os
import random
import threading
import time
import json
import subprocess
import shutil

from openai import AzureOpenAI


_clients = {}
_client_lock = threading.Lock()
_token_cache = {}
_token_lock = threading.Lock()


def _az_cmd() -> str:
    candidates = [
        os.environ.get("AZ_CLI"),
        shutil.which("az"),
        shutil.which("az.cmd"),
        r"C:\Program Files\Microsoft SDKs\Azure\CLI2\wbin\az.cmd",
        r"C:\Program Files (x86)\Microsoft SDKs\Azure\CLI2\wbin\az.cmd",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return "az"


def _token_provider(scope: str):
    def get_token() -> str:
        now = time.time()
        with _token_lock:
            cached = _token_cache.get(scope)
            if cached and cached["expires_on"] - now > 180:
                return cached["token"]
            # Avoid AzureCliCredential under many Python worker threads; it can spawn
            # concurrent `az` processes and intermittently fail. Fetch once via az CLI
            # and cache the token in-process.
            raw = subprocess.check_output(
                [_az_cmd(), "account", "get-access-token", "--scope", scope, "-o", "json"],
                text=True,
                stderr=subprocess.STDOUT,
            )
            data = json.loads(raw)
            exp = now + 45 * 60
            # expiresOn is local time string; if parsing is annoying, a conservative
            # 45-minute cache is enough for these experiment runs.
            _token_cache[scope] = {"token": data["accessToken"], "expires_on": exp}
            return data["accessToken"]

    return get_token


def _clear_token():
    with _token_lock:
        _token_cache.clear()


def _client():
    endpoint = os.environ.get("TRAPI_ENDPOINT")
    scope = os.environ.get("TRAPI_SCOPE")
    if not endpoint or not scope:
        raise RuntimeError(
            "Set TRAPI_ENDPOINT and TRAPI_SCOPE for an approved Azure OpenAI endpoint."
        )
    key = (
        scope,
        os.environ.get("TRAPI_APIPATH", ""),
        os.environ.get("TRAPI_API_VERSION", "2025-04-01-preview"),
        endpoint,
    )
    if key not in _clients:
        with _client_lock:
            if key not in _clients:
                scope, apipath, api_version, endpoint = key
                credential = _token_provider(scope)
                _clients[key] = AzureOpenAI(
                    azure_endpoint=endpoint,
                    azure_ad_token_provider=credential,
                    api_version=api_version,
                )
    return _clients[key]


def responses_input(
    input_items,
    model: str,
    max_output_tokens: int = 5000,
    retries: int = 6,
) -> str:
    """Generate from a structured Responses API input sequence."""
    last = None
    for attempt in range(retries):
        try:
            response = _client().responses.create(
                model=model,
                input=input_items,
                max_output_tokens=max_output_tokens,
                timeout=120,
            )
            text = getattr(response, "output_text", None) or ""
            if text.strip():
                return text
            last = "empty output_text"
            time.sleep(0.5 + random.uniform(0, 0.5))
            continue
        except Exception as e:  # noqa: BLE001
            last = str(e)
            if "401" in last or "403" in last or "AuthenticationError" in last:
                _clear_token()  # force token refresh on next attempt (long-session expiry)
            time.sleep(min(45, 2 ** attempt) + random.uniform(0, 1.5))
    raise RuntimeError(f"TRAPI call failed after {retries} retries: {last}")


def responses_text(
    prompt: str,
    model: str,
    max_output_tokens: int = 5000,
    retries: int = 6,
) -> str:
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
