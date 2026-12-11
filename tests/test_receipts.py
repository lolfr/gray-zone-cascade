from grayzone import ScriptedLLM
from grayzone.domains import receipts as r


def catalogue():
    c = r.Catalogue()
    for label in ["Dark chocolate", "Oat drink", "Coffee capsules"]:
        c.add_item(label)
    return c


def boom(*a):
    raise AssertionError("LLM must not be called")


def test_fuzzy_then_alias_without_llm():
    res = r.ReceiptResolver(catalogue(), ScriptedLLM(boom))
    a = res.resolve({"label": "OAT DRINK 1L", "shop": "S"})
    b = res.resolve({"label": "OAT DRINK 1L", "shop": "S"})
    assert (a["decided_by"], b["decided_by"]) == ("g3_fuzzy", "g1_alias") and a["item"] == "Oat drink"


def test_llm_must_pick_a_candidate():
    llm = ScriptedLLM(lambda *a: {"kind": "item", "item_id": 3, "label": "", "confidence": 0.99})
    res = r.ReceiptResolver(catalogue(), llm)
    out = res.resolve({"label": "XQZ 3T SF", "shop": "S"})         # no candidates shown
    assert out["status"] == r.PENDING and len(res.human_queue) == 1


def test_llm_low_confidence_goes_to_human_with_proposal():
    llm = ScriptedLLM(lambda *a: {"kind": "new", "item_id": 0, "label": "Whisky", "confidence": 0.5})
    res = r.ReceiptResolver(catalogue(), llm)
    out = res.resolve({"label": "XQZ 3T SF", "shop": "S"})
    assert out["status"] == r.PENDING and res.human_queue[0]["proposal"]["label"] == "Whisky"


def test_new_item_then_regrounding_prevents_duplicates():
    llm = ScriptedLLM([{"kind": "new", "item_id": 0, "label": "Basmati rice", "confidence": 0.9}])
    res = r.ReceiptResolver(catalogue(), llm)
    first = res.resolve({"label": "RIZ BASMATI RICE 1KG", "shop": "S"})
    second = res.resolve({"label": "BASMATI RICE 500G", "shop": "T"})   # other shop: no alias
    assert first["decided_by"] == "g4_llm" and second["decided_by"] == "g3_fuzzy"
    assert second["item_id"] == first["item_id"] and len(llm.calls) == 1


def test_disabled_llm_queues_for_human():
    res = r.ReceiptResolver(catalogue())
    assert res.resolve({"label": "XQZ", "shop": "S"})["status"] == r.PENDING
