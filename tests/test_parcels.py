from grayzone.domains import parcels as p


def test_allowlist_rejects_garbage_even_with_hint():
    assert p.classify_tracking("1234567890123456")["reason"] == "garbage:order_id"
    assert p.classify_tracking("ORDER-55", "UPS")["accepted"] is False
    assert p.carrier_candidates("ORDER-55", "UPS") == []


def test_country_anchored_format_beats_generic_s10():
    r = p.classify_tracking("ce 012345678 de")
    assert r["accepted"] and r["carrier"] == "de_post" and r["tracking_number"] == "CE012345678DE"


def test_hint_picks_inside_family_and_longest_keyword_wins():
    assert p.classify_tracking("CE012345678DE", "DHL")["carrier"] == "de_post"
    assert p.hint_family("DHL Global Mail") == ["de_post"]
    assert p.classify_tracking("XA123456789FR", "Chronopost")["carrier"] == "express_fr"
    assert p.classify_tracking("XA123456789FR")["carrier"] == "fr_post"      # ambiguous default


def test_hint_overrides_attribution_not_acceptance():
    r = p.classify_tracking("1Z999AA10123456784", "FedEx")
    assert r["accepted"] and r["carrier"] == "fedex" and r["reason"] == "hint_override_format"


def test_candidates_order():
    assert p.carrier_candidates("1234567890123", "Chronopost") == ["express_fr", "fr_post"]


def test_nature_cascade_fail_open():
    c = p.nature_cascade()
    assert c.run({"merchant": "FreshMart", "nature_llm": "physical"}).label == "groceries"
    assert c.run({"merchant": "Shop", "nature_llm": "Digital"}).label == "digital"
    r = c.run({"merchant": "Shop", "nature_llm": "spaceship"})
    assert r.label == "physical" and r.abstained


def test_placeholders_and_proof():
    assert p.is_placeholder("Not specified in the excerpt") and not p.is_placeholder("Desk lamp")
    mails = ["Order A-1042 shipped, tracking 1Z999AA10123456784"]
    assert p.link_is_proven("1z999aa10123456784", "A-1042", mails)
    assert not p.link_is_proven("1Z999AA10123456784", "A-9999", mails)
