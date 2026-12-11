"""llm.py — the LLM as the LAST stage of a cascade, behind a small client interface.

The client contract is one method::

    complete_json(system: str, user: str, schema: dict) -> dict

It must return a JSON object that the caller will still validate (constrained
decoding is a strong hint, not a proof). Three implementations ship:

* ``OpenAICompatibleClient``: any server exposing ``POST /v1/chat/completions``
  (llama.cpp server, vLLM, Ollama's OpenAI endpoint, a hosted API...). Temperature 0,
  ``response_format = json_schema``. Standard library only.
* ``DisabledLLM``: the default when no endpoint is configured. The LLM stage then
  abstains with reason ``"llm_disabled"`` and the cascade falls back — the rest of
  the pipeline keeps working without a model.
* ``ScriptedLLM``: a deterministic stand-in (callable or fixed answers) for tests
  and the offline demo.

``LLMClassifierStage`` turns any client into a cascade stage with a CLOSED label
set (the schema's ``enum``), ``unknown`` allowed as an honest answer, a confidence
floor, a daily call cap and fail-closed error handling.
"""
from __future__ import annotations

import json
import os
import urllib.request
from collections import Counter
from datetime import date
from typing import Any, Callable, Optional, Protocol, Sequence

from .core import Abstain, Decision


class LLMUnavailable(RuntimeError):
    pass


class LLMClient(Protocol):
    enabled: bool

    def complete_json(self, system: str, user: str, schema: dict) -> dict: ...


class DisabledLLM:
    enabled = False

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        raise LLMUnavailable("no LLM endpoint configured")


class ScriptedLLM:
    """Deterministic fake. ``script`` is either a callable ``(system, user, schema) -> dict``
    or a list of answers returned in order. Every call is recorded in ``calls``."""
    enabled = True

    def __init__(self, script: "Callable[[str, str, dict], dict] | Sequence[dict]"):
        self._fn = script if callable(script) else None
        self._queue = None if callable(script) else list(script)
        self.calls: list[dict] = []

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        self.calls.append({"system": system, "user": user, "schema": schema})
        if self._fn is not None:
            return self._fn(system, user, schema)
        if not self._queue:
            raise LLMUnavailable("scripted LLM has no answer left")
        return self._queue.pop(0)


class OpenAICompatibleClient:
    """Minimal client for an OpenAI-compatible chat-completions endpoint.

    ``base_url`` is the API root, e.g. ``http://localhost:8080/v1``."""
    enabled = True

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None,
                 timeout_s: float = 120.0, max_tokens: int = 200):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_tokens = max_tokens

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "strict": True,
                                                "schema": schema}},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(payload).encode("utf-8"), headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            body = json.load(r)
        content = (body["choices"][0]["message"].get("content") or "").strip()
        return parse_json_object(content)


def client_from_env() -> LLMClient:
    """``GRAYZONE_LLM_URL`` / ``GRAYZONE_LLM_MODEL`` / ``GRAYZONE_LLM_API_KEY``.
    No URL -> ``DisabledLLM`` (the cascade still runs, the LLM stage abstains)."""
    url = os.environ.get("GRAYZONE_LLM_URL", "").strip()
    if not url:
        return DisabledLLM()
    return OpenAICompatibleClient(url, os.environ.get("GRAYZONE_LLM_MODEL", "local-model"),
                                  os.environ.get("GRAYZONE_LLM_API_KEY") or None)


def parse_json_object(text: str) -> dict:
    """Parse a JSON object, tolerating prose or code fences around it."""
    try:
        out = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"no JSON object in model output: {text[:120]!r}")
        out = json.loads(text[start:end + 1])
    if not isinstance(out, dict):
        raise ValueError("model output is not a JSON object")
    return out


def label_schema(labels: Sequence[str]) -> dict:
    """JSON schema for a closed-set classification answer."""
    return {
        "type": "object",
        "properties": {"label": {"type": "string", "enum": list(labels)},
                       "confidence": {"type": "number"}},
        "required": ["label", "confidence"],
        "additionalProperties": False,
    }


class DailyCap:
    """At most ``limit`` calls per calendar day (``None`` = unlimited)."""

    def __init__(self, limit: Optional[int], today: Callable[[], date] = date.today):
        self.limit, self.today, self.used = limit, today, Counter()

    def take(self) -> bool:
        if self.limit is None:
            return True
        d = self.today()
        if self.used[d] >= self.limit:
            return False
        self.used[d] += 1
        return True


class LLMClassifierStage:
    """Cascade stage: ask the model for ONE label from a closed set.

    * Output outside the enum -> abstain (``"out_of_enum"``); never coerced.
    * ``unknown`` is a legitimate answer and is returned as a decision.
    * ``confidence < min_confidence`` -> abstain (``"below_threshold"``).
      Note: self-reported LLM confidence is usually poorly calibrated (in production
      it sat at 0.93-1.0 almost regardless of correctness), so the threshold is a
      weak guard; the closed enum and downstream validation are the strong ones.
    * Transport/parse errors propagate; the cascade records them and moves on.
    """

    def __init__(self, client: LLMClient, labels: Sequence[str], system: str,
                 render: Callable[[Any, dict], str], name: str = "llm",
                 min_confidence: float = 0.0, daily_cap: Optional[int] = None):
        self.client, self.labels, self.system, self.render = client, list(labels), system, render
        self.name, self.min_confidence = name, min_confidence
        self.cap = DailyCap(daily_cap)
        self.schema = label_schema(self.labels)

    def decide(self, item: Any, ctx: dict):
        if not getattr(self.client, "enabled", True):
            return Abstain("llm_disabled")
        if not self.cap.take():
            return Abstain("daily_cap")
        ans = self.client.complete_json(self.system, self.render(item, ctx), self.schema)
        label = ans.get("label")
        if label not in self.labels:
            return Abstain("out_of_enum", {"raw_label": label})
        try:
            conf = float(ans.get("confidence"))
        except (TypeError, ValueError):
            conf = 0.0
        if conf < self.min_confidence:
            return Abstain("below_threshold", {"label": label, "confidence": conf})
        return Decision(label, round(conf, 3), {"via": "llm"})
