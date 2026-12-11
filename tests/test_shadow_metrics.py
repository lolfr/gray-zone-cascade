from grayzone import ShadowRunner
from grayzone.metrics import coverage, ece, evaluate


def test_shadow_never_raises_and_breaker_opens():
    now = [0.0]
    calls = []

    def flaky(item):
        calls.append(item)
        raise TimeoutError("model down")

    s = ShadowRunner(flaky, pause_s=600, clock=lambda: now[0])
    s.observe(1, "m1", "a")
    s.observe(2, "m2", "a")                    # breaker open: not called
    assert calls == ["m1"] and s.errors == 1 and s.records == []
    now[0] = 601
    s.observe(3, "m3", "a")
    assert calls == ["m1", "m3"]


def test_report_and_arbitration():
    answers = {1: ("a", 0.95), 2: ("b", 0.95), 3: ("c", 0.5), 4: ("a", 0.6)}
    s = ShadowRunner(lambda i: (answers[i][0], answers[i][1], {}))
    for i, primary in [(1, "a"), (2, "a"), (3, "a"), (4, "a")]:
        s.observe(i, i, primary, 0.9, "llm")
    rep = s.report(truth={2: "a", 3: "c"})
    assert rep["n"] == 4 and rep["agree"] == 2
    assert rep["shadow_confident_ge_0.9"] == 2 and rep["confident_agreement_rate"] == 0.5
    assert rep["arbitration"] == {"primary_right": 1, "shadow_right": 1}
    assert rep["shadow_wrong_at_ge_0.9"] == 1


def test_metrics():
    assert ece([1.0, 1.0], [True, True]) == 0.0
    assert ece([0.9, 0.9], [False, False]) == 0.9
    cov = coverage([0.95, 0.6, 0.92], [True, True, False], thresholds=(0.9,))
    assert cov == {"0.9": {"share_decided": 0.667, "accuracy": 0.5}}
    ev = evaluate([("a", 0.95), ("b", 0.4)], ["a", "a"])
    assert ev["accuracy"] == 0.5 and ev["confident_errors_ge_0.9"] == 0
