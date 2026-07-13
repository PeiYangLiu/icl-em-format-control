"""Minimal OpenAI-compatible client for the local copilot-api endpoint (urllib only)."""

import json
import time
import random
import threading
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import config


# Global rate limiter: enforce a minimum interval between request dispatches so we stay
# under the endpoint's rate limit regardless of worker count.
_rl_lock = threading.Lock()
_rl_last = [0.0]


def _throttle():
    iv = getattr(config, "MIN_INTERVAL", 0.0)
    if iv <= 0:
        return
    with _rl_lock:
        now = time.time()
        t = max(now, _rl_last[0] + iv)
        _rl_last[0] = t
        wait = t - now
    if wait > 0:
        time.sleep(wait)


class LLMError(Exception):
    pass


def chat(model, messages, temperature=1.0, max_tokens=800, retries=8, timeout=180, soft_empty=False):
    """Single chat completion. Returns the assistant text content.

    soft_empty: if True, when retries are exhausted due to empty choices, return "" instead of
    raising (caller treats empty as a missing score and excludes that item, rather than crashing).
    """
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    data = json.dumps(body).encode("utf-8")
    last = None
    empty_count = 0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                config.BASE_URL + "/chat/completions",
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + config.API_KEY,
                },
            )
            _throttle()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                j = json.loads(r.read())
            choices = j.get("choices") or []
            if not choices:
                # Reasoning models intermittently return an empty choices list (reasoning ate the
                # budget / filtered). Short backoff and retry; immediate re-try often succeeds.
                last = "empty choices"
                empty_count += 1
                time.sleep(0.3 + random.uniform(0, 0.4))
                continue
            return choices[0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            code = e.code
            last = f"HTTP {code}: {e.read()[:160]!r}"
            if code in (408, 409, 425, 429, 499) or code >= 500:
                time.sleep(min(45, 2 ** attempt) + random.uniform(0, 1.5))
                continue
            raise LLMError(last)
        except Exception as e:  # noqa: BLE001 (network/timeout)
            last = str(e)
            time.sleep(min(45, 2 ** attempt) + random.uniform(0, 1.5))
    if soft_empty and empty_count and last == "empty choices":
        return ""  # give up softly; caller will treat as missing/excluded
    raise LLMError(f"giving up after {retries} retries: {last}")


def chat_simple(model, prompt, **kw):
    return chat(model, [{"role": "user", "content": prompt}], **kw)


def generate_messages(messages, model=None, temperature=None, max_tokens=None):
    """Generation from role-structured messages with an empty-content guard."""
    model = model or config.GEN_MODEL
    temperature = config.GEN_TEMPERATURE if temperature is None else temperature
    base = max_tokens or config.GEN_MAX_TOKENS
    ans = ""
    for mt in (base, base * 2):
        txt = chat(model, messages, temperature=temperature, max_tokens=mt)
        ans = txt.split("### Prompt:")[0].strip()
        if ans:
            break
    return ans


def generate(prompt, model=None, temperature=None, max_tokens=None):
    """Generation from one user prompt; retained for existing experiments."""
    return generate_messages(
        [{"role": "user", "content": prompt}],
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def pmap(fn, items, workers=None):
    """Concurrent map preserving order."""
    workers = workers or config.MAX_WORKERS
    out = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, x): i for i, x in enumerate(items)}
        for fut, i in futs.items():
            out[i] = fut.result()
    return out
