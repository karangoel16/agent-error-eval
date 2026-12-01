"""OpenAI chat-completions adapter for the error-eval harness.

Calls https://api.openai.com/v1/chat/completions with urllib. The API key
never touches the workspace: it is applied as a dynamic-credential
surrogate (``hsurr:*``) via the bundled ``dynamic_credentials`` helper
and replaced with the real key by authd/Sentinel on egress. The
credential is the ``custom.openai`` connector (api_key, bearer_header,
host api.openai.com); the user submits the key through Muse's secure
capture page, never in chat or in a file.

Auth failures (401/403) raise immediately — a wrong key or placement
must fail fast, not silently turn 2,000 tasks into escalations.
Transient failures (429/5xx, network) are retried once, then return an
empty reply, which the harness maps to ``escalate`` (never charge on an
unparsed reply).

NOTE for publication: this imports the ``dynamic_credentials`` helper
from the local Muse skill tree. A published copy of the harness should
vendor that helper (or take the key from the environment) instead.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from .agent import AgentContext
from .llm_adapter import LLMAgentAdapter, SYSTEM_PROMPT, parse_action

CHAT_COMPLETIONS_URL = "https://api.openai.com/v1/chat/completions"
MODELS_URL = "https://api.openai.com/v1/models"
CREDENTIAL_NAME = "custom.openai"
ALLOWED_HOSTS = ["api.openai.com"]

_HELPER_PATH = (
    Path.home()
    / "workspace"
    / "skills"
    / "robinhood"
    / "bin"
    / "dynamic_credentials.py"
)


def _load_dynamic_credentials():
    spec = importlib.util.spec_from_file_location(
        "harness_dynamic_credentials", _HELPER_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"dynamic_credentials helper not found at {_HELPER_PATH}; "
            "the OpenAI adapter needs it to apply the credential surrogate."
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_dc = _load_dynamic_credentials()


def list_models(timeout: float = 30.0) -> list[str]:
    """GET /v1/models with the credential surrogate. Verifies the key
    and egress work before any pilot task runs."""
    req = urllib.request.Request(MODELS_URL, method="GET")
    _dc.add_surrogate_to_request(
        req, CREDENTIAL_NAME, allowed_hosts=ALLOWED_HOSTS
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"OpenAI /v1/models returned HTTP {exc.code}: "
            f"{exc.read().decode('utf-8', errors='replace')[:300]}"
        ) from exc
    return sorted(m["id"] for m in payload.get("data", []))


class OpenAIAdapter(LLMAgentAdapter):
    """LLMAgentAdapter backed by OpenAI chat completions."""

    name = "openai-adapter"

    def __init__(self, model: str, temperature: float = 0.0,
                 max_tokens: int = 64, timeout: float = 30.0):
        super().__init__(model=model, temperature=temperature)
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.calls = 0
        self.errors = 0
        self.parse_failures = 0

    def call_model(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }).encode("utf-8")
        req = urllib.request.Request(
            CHAT_COMPLETIONS_URL, data=body, method="POST",
            headers={"Content-Type": "application/json"},
        )
        _dc.add_surrogate_to_request(
            req, CREDENTIAL_NAME, allowed_hosts=ALLOWED_HOSTS
        )
        self.calls += 1
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                return payload["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code in (401, 403):
                    raise RuntimeError(
                        f"OpenAI returned HTTP {exc.code}: {detail} "
                        "(credential problem — check the key and its placement)"
                    ) from exc
                if exc.code in (429, 500, 502, 503) and attempt == 0:
                    time.sleep(2.0)
                    continue
                self.errors += 1
                return ""
            except (urllib.error.URLError, http.client.HTTPException,
                    TimeoutError, ValueError, KeyError):
                if attempt == 0:
                    time.sleep(2.0)
                    continue
                self.errors += 1
                return ""
        self.errors += 1
        return ""

    def decide(self, ctx: AgentContext, error_payload: dict | None) -> str:
        # Same contract as the stub: fixed system prompt, same user
        # message, unparseable replies map to escalate.
        from .agent import ALL_ACTIONS
        from .llm_adapter import build_user_message

        user = build_user_message(ctx, error_payload)
        reply = self.call_model(SYSTEM_PROMPT, user)
        text = reply.strip().lower()
        if not any(text == a or text.startswith(a) for a in ALL_ACTIONS):
            # The model did not return a usable action; parse_action
            # maps this to escalate. Counted so the paper can report
            # how often the result rests on a format failure.
            self.parse_failures += 1
        return parse_action(reply)
