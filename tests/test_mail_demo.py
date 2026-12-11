from grayzone import Cascade, ScriptedLLM
from grayzone.domains import mail
from grayzone.text import demunge, dedup_key, sender_domain, token_set_ratio

LEX = {"senders": {"post.test": "order_tracking"},
       "templates": {"order_tracking": [r"shipped"]},
       "fields": {"order_tracking": [r"\b1Z[A-Z0-9]{16}\b"]}}


def test_demunge():
    assert demunge("ops_at_shop_example_com_k3j_a1@relay.example.net") == "ops@shop.example.com"
    assert demunge("plain@relay.example.net") == "plain@relay.example.net"
    assert demunge("x_at_nodomain_zz@relay.example.net") == "x_at_nodomain_zz@relay.example.net"
    assert sender_domain("noreply_at_parcelpost_test_k3_a1@relay.example.net") == "parcelpost.test"


def test_dedup_ignores_tracking_urls_and_case():
    assert dedup_key("Receipt https://t.example/abc  OK") == dedup_key("receipt https://t.example/xyz ok")


def test_token_set_ratio_bounds():
    assert token_set_ratio("a b c", "c b a") == 100
    assert token_set_ratio("oat drink", "coffee capsules") < 50


def test_lexicon_needs_all_three_signals():
    st = mail.LexiconStage(LEX)
    full = {"sender": "n@post.test", "subject": "Shipped", "snippet": "1Z999AA10123456784"}
    weak = {"sender": "n@post.test", "subject": "Shipped", "snippet": "soon"}
    assert st.decide(full, {}).confidence == 1.0
    assert st.decide(weak, {}).reason == "below_threshold"


def test_router_unknown_and_dropped():
    router, reuse = mail.build_router(LEX, ["spam.test"],
                                      ScriptedLLM(lambda *a: {"label": "unknown", "confidence": 0.9}))
    assert router.run({"sender": "a@spam.test", "subject": "", "snippet": ""}).label == "dropped"
    r = router.run({"sender": "a@b.test", "subject": "hm", "snippet": "?"})
    assert r.label == "unknown" and r.decided_by == "llm"


def test_naive_bayes_shadow_returns_distribution():
    nb = mail.NaiveBayesShadow().fit(
        [{"sender": "a@post.test", "subject": "parcel shipped", "snippet": ""},
         {"sender": "b@bank.test", "subject": "statement", "snippet": "balance"}],
        ["order_tracking", "financial"])
    label, conf, probs = nb({"sender": "a@post.test", "subject": "parcel", "snippet": ""})
    assert label == "order_tracking" and abs(sum(probs.values()) - 1) < 1e-3 and set(probs) == set(mail.CATEGORIES)


def test_demo_runs_offline_with_and_without_llm(capsys):
    from examples import demo
    from grayzone import DisabledLLM
    out = demo.run(ScriptedLLM(demo.scripted_model))
    assert out["mail_eval"]["accuracy"] == 1.0 and out["human_queue"] == 1
    out = demo.run(DisabledLLM())
    funnel = {r["stage"]: r["n"] for r in out["mail_funnel"]}
    assert funnel["llm"] == 0 and funnel["fallback"] > 0
