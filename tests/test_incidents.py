"""Acceptance cases T1-T6 of the incident-correlation spec, on synthetic events."""
import pytest

from grayzone import ScriptedLLM
from grayzone.domains import entities as ent
from grayzone.domains.incidents import IncidentEngine, connect, mail_event

CFG = {"denylist_domains": []}


@pytest.fixture
def engine():
    return IncidentEngine(connect(), ScriptedLLM(lambda *a: pytest.fail("LLM must not be called")), CFG)


def alert(at, card="4242", amount="49,00", mid=None, refs=None, text=None):
    return mail_event("Payment failed", text or f"Your payment of {amount} € with card ••{card} failed.",
                      "billing@saas.test", at, message_id=mid, mail_refs=refs)


def state(engine, iid):
    return engine.conn.execute("SELECT state FROM incident WHERE id=?", (iid,)).fetchone()["state"]


def test_t1_alert_then_receipt_resolves_one_incident_without_llm(engine):
    a = engine.process(alert("2026-01-05T08:00:00", mid="<m1@saas.test>"))
    r = engine.process(mail_event("Receipt", "Receipt: 49,00 € paid with card ••4242.",
                                  "billing@saas.test", "2026-01-05T11:00:00"))
    assert r["decision"] == "attach" and r["gate"] == "g1_thread_entities"
    assert r["incident_id"] == a["incident_id"] and state(engine, a["incident_id"]) == "resolved"


def test_t1b_threading(engine):
    a = engine.process(alert("2026-01-05T08:00:00", mid="<m1@saas.test>"))
    r = engine.process(mail_event("Re: hello", "a reply with no entities at all", "x@other.test",
                                  "2026-01-05T09:00:00", mail_refs="<m1@saas.test>"))
    assert r["incident_id"] == a["incident_id"] and r["gate"] == "g1_thread_entities"


def test_t2_same_entities_outside_window_are_two_incidents(engine):
    a = engine.process(alert("2026-01-05T08:00:00"))
    b = engine.process(alert("2026-02-05T08:00:00", text="Your payment of 49,00 € with card ••4242 failed again."))
    assert a["incident_id"] != b["incident_id"] and b["decision"] == "new"


def test_t3_exact_duplicate_writes_nothing(engine):
    engine.process(alert("2026-01-05T08:00:00"))
    d = engine.process(alert("2026-01-05T08:00:00"))
    assert d["decision"] == "duplicate" and d["gate"] == "g0_exact_hash" and d["event_id"] is None
    assert engine.conn.execute("SELECT COUNT(*) FROM event").fetchone()[0] == 1


def test_t4_close_paraphrase_attaches_by_fuzzy(engine):
    a = engine.process(mail_event("Unusual sign-in", "Unusual sign-in detected on your cloud account from a new browser",
                                  "sec@cloud.test", "2026-01-06T09:00:00"))
    b = engine.process(mail_event("Unusual sign-in", "Unusual sign-in detected on your cloud account from a new device",
                                  "sec@other.test", "2026-01-06T10:00:00"))
    assert b["gate"] == "g2_fts_fuzzy" and b["incident_id"] == a["incident_id"]


def test_conflicting_card_never_merges_on_template(engine):
    engine.process(alert("2026-01-05T08:00:00", card="1111", amount="10,00"))
    d = engine.process(alert("2026-01-05T09:00:00", card="2222", amount="20,00"))
    assert d["decision"] == "new"


def _gray(engine, answer):
    engine.cascade.stages[-1].client = ScriptedLLM([answer])
    a = engine.process(mail_event("Unusual sign-in", "Unusual sign-in detected on your cloud account from a new browser",
                                  "sec@cloud.test", "2026-01-06T09:00:00"))
    b = engine.process(mail_event("Access restored", "Unusual sign-in detected on your cloud account was reviewed and access restored",
                                  "sec@cloud.test", "2026-01-06T15:00:00"))
    return a, b


def test_t5_gray_zone_goes_to_llm_and_resolves(engine):
    a, b = _gray(engine, {"relation": "update", "incident_id": 1, "new_state": "resolved", "confidence": 0.9})
    assert b["gate"] == "g3_llm" and b["incident_id"] == a["incident_id"]
    assert state(engine, a["incident_id"]) == "resolved"


def test_t6_low_confidence_is_fail_closed_and_journaled(engine):
    a, b = _gray(engine, {"relation": "update", "incident_id": 1, "new_state": "none", "confidence": 0.3})
    assert b["decision"] == "new"
    row = engine.conn.execute("SELECT relation, kept FROM gate3_journal").fetchone()
    assert (row["relation"], row["kept"]) == ("update", 0)


def test_llm_cannot_attach_to_an_incident_it_was_not_shown(engine):
    a, b = _gray(engine, {"relation": "update", "incident_id": 99, "new_state": "open", "confidence": 1.0})
    assert b["decision"] == "new"


def test_llm_error_falls_back_to_new(engine):
    engine.cascade.stages[-1].client = ScriptedLLM([])     # raises: no answer left
    engine.process(mail_event("Unusual sign-in", "Unusual sign-in detected on your cloud account from a new browser",
                              "sec@cloud.test", "2026-01-06T09:00:00"))
    b = engine.process(mail_event("Access restored", "Unusual sign-in detected on your cloud account was reviewed and access restored",
                                  "sec@cloud.test", "2026-01-06T15:00:00"))
    assert b["decision"] == "new" and any(s.outcome == "error" for s in b["trace"])


def test_entity_extraction():
    e = ent.extract("Paid €50 000 and 1 250,50 EUR with card **4242", "x@Shop.test")
    assert e == {"amount": ["1250.50", "50000.00"], "last4": ["4242"], "domain": "shop.test"}
    assert ent.extract("0,00 €") == {}
    assert ent.guess_kind("Receipt after your failed payment") == "resolution"
    assert ent.guess_kind("Job alert: new roles") == "info"
    assert ent.common_strong({"domain": "mail.example"}, {"domain": "mail.example"}, ["mail.example"]) == 0
