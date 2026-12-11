import io
import json
import urllib.request

import pytest

from grayzone import Cascade, DisabledLLM, LLMClassifierStage, OpenAICompatibleClient, ScriptedLLM
from grayzone.llm import client_from_env, parse_json_object

LABELS = ["a", "b", "unknown"]


def stage(client, **kw):
    return LLMClassifierStage(client, LABELS, "sys", lambda item, ctx: str(item), **kw)


def run(st, item="x"):
    return Cascade([st], labels=LABELS).run(item)


def test_valid_answer_decides():
    r = run(stage(ScriptedLLM([{"label": "b", "confidence": 0.8}])))
    assert (r.label, r.decided_by, r.confidence) == ("b", "llm", 0.8)


def test_unknown_is_an_honest_answer():
    r = run(stage(ScriptedLLM([{"label": "unknown", "confidence": 0.9}])))
    assert r.label == "unknown" and r.decided_by == "llm"


def test_out_of_enum_abstains():
    r = run(stage(ScriptedLLM([{"label": "c", "confidence": 0.99}])))
    assert r.abstained and r.trace[0].detail == "out_of_enum"


def test_threshold_and_cap():
    st = stage(ScriptedLLM(lambda *a: {"label": "a", "confidence": 0.5}), min_confidence=0.6)
    assert run(st).trace[0].detail == "below_threshold"
    st = stage(ScriptedLLM(lambda *a: {"label": "a", "confidence": 0.9}), daily_cap=1)
    assert run(st).label == "a"
    assert run(st).trace[0].detail == "daily_cap"


def test_disabled_llm_abstains_without_error():
    r = run(stage(DisabledLLM()))
    assert r.abstained and r.trace[0].outcome == "abstained" and r.trace[0].detail == "llm_disabled"


def test_client_from_env(monkeypatch):
    monkeypatch.delenv("GRAYZONE_LLM_URL", raising=False)
    assert isinstance(client_from_env(), DisabledLLM)
    monkeypatch.setenv("GRAYZONE_LLM_URL", "http://localhost:9/v1")
    assert isinstance(client_from_env(), OpenAICompatibleClient)


def test_openai_client_payload_and_parsing(monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        seen["auth"] = req.get_header("Authorization")
        content = 'Sure: {"label": "a", "confidence": 0.7}'
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    cl = OpenAICompatibleClient("http://localhost:9/v1/", "m", api_key="k")
    r = run(stage(cl))
    assert r.label == "a"
    assert seen["url"] == "http://localhost:9/v1/chat/completions"
    assert seen["body"]["temperature"] == 0
    assert seen["body"]["response_format"]["json_schema"]["schema"]["properties"]["label"]["enum"] == LABELS
    assert seen["auth"] == "Bearer k"


def test_parse_json_object():
    assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        parse_json_object("no json here")
