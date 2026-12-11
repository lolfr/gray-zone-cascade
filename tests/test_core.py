import json

import pytest

from grayzone import Abstain, Cascade, Decision, jsonl_journal


class Fixed:
    def __init__(self, name, out=None, exc=None):
        self.name, self.out, self.exc, self.calls = name, out, exc, 0

    def decide(self, item, ctx):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.out


def test_first_decision_wins_and_later_stages_are_not_called():
    a, b = Fixed("a", Decision("x", 0.9)), Fixed("b", Decision("y"))
    res = Cascade([a, b], labels={"x", "y", "unknown"}).run("item")
    assert (res.label, res.decided_by, res.confidence) == ("x", "a", 0.9)
    assert b.calls == 0
    assert [s.outcome for s in res.trace] == ["decided"]


def test_abstentions_fall_through_to_fallback():
    res = Cascade([Fixed("a"), Fixed("b", Abstain("below_threshold"))],
                  labels={"x", "unknown"}).run("item")
    assert res.label == "unknown" and res.abstained and res.decided_by == "fallback"
    assert [(s.stage, s.outcome, s.detail) for s in res.trace] == [
        ("a", "abstained", None), ("b", "abstained", "below_threshold")]


def test_error_is_fail_closed():
    res = Cascade([Fixed("boom", exc=RuntimeError("down")), Fixed("ok", Decision("x"))],
                  labels={"x", "unknown"}).run("item")
    assert res.label == "x" and res.trace[0].outcome == "error" and "down" in res.trace[0].detail


def test_label_outside_closed_set_is_rejected_not_coerced():
    res = Cascade([Fixed("hallucinating", Decision("spaceship"))], labels={"x", "unknown"}).run(1)
    assert res.label == "unknown" and res.trace[0].outcome == "rejected"


def test_ctx_is_shared_between_stages():
    class Producer:
        name = "p"
        def decide(self, item, ctx):
            ctx["candidates"] = [7]
    class Consumer:
        name = "c"
        def decide(self, item, ctx):
            return Decision("x", meta={"seen": ctx["candidates"]})
    assert Cascade([Producer(), Consumer()], labels={"x", "unknown"}).run(0).meta == {"seen": [7]}


def test_funnel_and_journal(tmp_path):
    path = tmp_path / "j.jsonl"
    c = Cascade([Fixed("a", Decision("x"))], labels={"x", "unknown"}, journal=jsonl_journal(str(path)))
    c.run(1); c.run(2)
    assert c.funnel_report() == [{"stage": "a", "n": 2, "share": 1.0},
                                 {"stage": "fallback", "n": 0, "share": 0.0}]
    lines = [json.loads(l) for l in path.read_text().splitlines()]
    assert len(lines) == 2 and lines[0]["decided_by"] == "a"


def test_predicate_label_set():
    c = Cascade([Fixed("a", Decision("42"))], labels=lambda l: l.isdigit() or l == "none",
                fallback_label="none")
    assert c.run(0).label == "42"


def test_configuration_errors():
    with pytest.raises(ValueError):
        Cascade([], labels={"x"}, fallback_label="unknown")
    with pytest.raises(ValueError):
        Cascade([Fixed("a"), Fixed("a")], labels={"unknown"})
