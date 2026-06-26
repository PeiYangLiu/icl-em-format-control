"""Minimal GitHub Copilot Responses API client for gpt-5.x judge calls."""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.request

import config


TOKEN_URL = "http://127.0.0.1:4399/token"
RESPONSES_URL = "https://api.githubcopilot.com/responses"
_token_info = {"token": None, "exp": 0}


class ResponsesError(Exception):
    pass


def _get_token() -> str:
    now = time.time()
    if _token_info["token"] and _token_info["exp"] - now > 120:
        return _token_info["token"]
    info = json.loads(urllib.request.urlopen(TOKEN_URL, timeout=20).read())
    tok = info["token"]
    # token is a semicolon-separated string; exp=... is embedded in it.
    exp = now + 20 * 60
    for part in tok.split(";"):
        if part.startswith("exp="):
            try:
                exp = float(part.split("=", 1)[1])
            except ValueError:
                pass
    _token_info.update(token=tok, exp=exp)
    return tok


def responses_text(prompt: str, model: str = "gpt-5.5", max_output_tokens: int = 2000, retries: int = 8) -> str:
    body = {"model": model, "input": prompt, "max_output_tokens": max_output_tokens}
    last = None
    for attempt in range(retries):
        tok = _get_token()
        req = urllib.request.Request(
            RESPONSES_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + tok,
                "Copilot-Integration-Id": "vscode-chat",
                "Editor-Version": "vscode/1.126.0",
                "OpenAI-Intent": "conversation-panel",
            },
        )
        try:
            j = json.loads(urllib.request.urlopen(req, timeout=180).read())
            txt = j.get("output_text")
            if txt is not None:
                return txt
            # fallback for responses output array
            out = []
            for item in j.get("output", []) or []:
                for c in item.get("content", []) or []:
                    if "text" in c:
                        out.append(c["text"])
            return "\n".join(out)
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
    raise ResponsesError(f"giving up after {retries} retries: {last}")
