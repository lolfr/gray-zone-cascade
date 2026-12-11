"""End-to-end demo on synthetic data: mail routing with a shadow classifier, incident
correlation, parcel decisions and receipt-line resolution.

    python -m examples.demo                 # offline: a scripted stand-in plays the LLM
    python -m examples.demo --no-llm        # LLM disabled: the cascades still run
    GRAYZONE_LLM_URL=http://localhost:8080/v1 GRAYZONE_LLM_MODEL=my-model \\
        python -m examples.demo --real-llm  # any OpenAI-compatible endpoint
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from grayzone import Cascade, ScriptedLLM, ShadowRunner, client_from_env
from grayzone.domains import incidents, mail, parcels, receipts
from grayzone.llm import DisabledLLM
from grayzone.metrics import evaluate

from . import synthetic as S

# ── a deterministic stand-in for the model (keyword heuristics) ────────────
_KEYWORDS = [
    ("recruitment", r"interview|applying|application|role"),
    ("service_security", r"verification code|sign-in|signed in"),
    ("order_tracking", r"parcel|order|delivered|shipped|delayed"),
    ("financial", r"invoice|statement|payment|eur\b"),
    ("medical", r"lab results|appointment on"),
    ("commercial_pub", r"sale|collection|discover"),
    ("newsletter_curated", r"editorial|long reads"),
    ("personal_admin", r"rent|lease"),
    ("self_care_appointment", r"haircut|booking"),
    ("work", r"rota|schedule"),
    ("personal_social", r"dinner|members|invited"),
]


def scripted_model(system: str, user: str, schema: dict) -> dict:
    props = schema["properties"]
    if "kind" in props:                                        # receipt line
        line = user.splitlines()[0]
        if "BAG" in line:
            return {"kind": "ignore", "item_id": 0, "label": "", "confidence": 0.9}
        m = re.search(r"\[(\d+)\] .*\(score ([\d.]+)\)", user)
        if m and float(m.group(2)) >= 0.5:
            return {"kind": "item", "item_id": int(m.group(1)), "label": "", "confidence": 0.85}
        return {"kind": "new", "item_id": 0, "label": "whisky?", "confidence": 0.5}
    if "label" in props:                                       # mail routing
        text = user.lower()
        for label, pat in _KEYWORDS:
            if re.search(pat, text):
                return {"label": label, "confidence": 0.95}    # overconfident, like the real thing
        return {"label": "unknown", "confidence": 0.9}
    if "relation" in props:                                    # incident arbiter
        ids = [int(i) for i in re.findall(r"\[(\d+)\]", user)]
        resolved = "restored" in user.split("CANDIDATE")[0].lower()
        return {"relation": "update" if ids else "new", "incident_id": ids[0] if ids else 0,
                "new_state": "resolved" if resolved else "open", "confidence": 0.9}
    raise ValueError("unexpected schema")


def section(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(0, 66 - len(title)))


def run(client, verbose: bool = False) -> dict:
    out: dict = {}

    # 1. mail routing + shadow ------------------------------------------------
    section("mail routing (cascade) + shadow classifier")
    router, reuse = mail.build_router(S.LEXICON, S.BLOCKLIST, client)
    shadow_model = mail.NaiveBayesShadow().fit(
        [{"sender": s, "subject": a, "snippet": b} for s, a, b, _ in S.SHADOW_TRAIN],
        [y for *_, y in S.SHADOW_TRAIN])
    shadow = ShadowRunner(shadow_model, tag="nb-v0")
    truth, preds = {}, []
    for mid, sender, subject, snippet, y in S.MAILS:
        m = {"sender": sender, "subject": subject, "snippet": snippet}
        res = router.run(m)
        reuse.remember(m, res.label)
        truth[mid] = y
        preds.append((res.label, res.confidence or 0.0))
        if res.label != mail.DROPPED:                          # dropped mail is never routed nor shadowed
            shadow.observe(mid, m, res.label, res.confidence, res.decided_by)
        if verbose:
            print(f"  #{mid:>2} {res.label:<22} by {res.decided_by:<10} (truth {y})")
    for row in router.funnel_report():
        print(f"  {row['stage']:<10} {row['n']:>3}  {row['share']:.0%}")
    out["mail_funnel"] = router.funnel_report()
    out["mail_eval"] = evaluate(preds, [truth[i] for i, *_ in S.MAILS])
    print(f"  router accuracy on synthetic set: {out['mail_eval']['accuracy']}")
    rep = shadow.report(truth=truth)
    out["shadow"] = rep
    print(f"  shadow agreement: {rep['agree']}/{rep['n']}  arbitration of disagreements: "
          f"{rep.get('arbitration')}")

    # 2. incidents --------------------------------------------------------------
    section("incident correlation (gates 0-3)")
    eng = incidents.IncidentEngine(incidents.connect(), client)
    for subj, body, sender, at, mid, refs in S.EVENTS:
        d = eng.process(incidents.mail_event(subj, body, sender, at, message_id=mid, mail_refs=refs))
        print(f"  {at[:13]} {subj[:28]:<28} -> {d['decision']:<9} by {d['gate']:<18} "
              f"incident {d['incident_id']}")
    states = eng.conn.execute("SELECT id, state FROM incident ORDER BY id").fetchall()
    print("  incidents:", ", ".join(f"#{r['id']} {r['state']}" for r in states))
    out["incident_funnel"] = eng.cascade.funnel_report()

    # 3. parcels ----------------------------------------------------------------
    section("parcels: tracking allow-list and nature of purchase")
    tracking = Cascade([parcels.TrackingStage()], labels=list(parcels.CARRIER_PATTERNS) + ["rejected"],
                       fallback_label="rejected")
    for raw, hint in S.TRACKING:
        r = tracking.run({"tracking": raw, "carrier_hint": hint})
        why = r.meta.get("reason") or r.trace[-1].detail
        print(f"  {raw:<20} hint={str(hint):<10} -> {r.label:<14} ({why})")
    nature = parcels.nature_cascade()
    for merchant, n in S.PURCHASES:
        r = nature.run({"merchant": merchant, "nature_llm": n})
        print(f"  {merchant:<14} extractor={str(n):<10} -> {r.label:<10} by {r.decided_by}")

    # 4. receipts ---------------------------------------------------------------
    section("receipt lines -> catalogue items")
    cat = receipts.Catalogue()
    for label in S.CATALOGUE:
        cat.add_item(label)
    cat.add_alias("ean:0000000000017", 3)
    resolver = receipts.ReceiptResolver(cat, client)
    for line in S.RECEIPT_LINES:
        r = resolver.resolve(line)
        print(f"  {line['label']:<34} -> {r['status']:<14} by {r['decided_by']:<10} {r.get('item', '')}")
    out["receipts_funnel"] = resolver.cascade.funnel_report()
    out["human_queue"] = len(resolver.human_queue)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-llm", action="store_true", help="disable the LLM stage")
    g.add_argument("--real-llm", action="store_true", help="use GRAYZONE_LLM_URL")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    a = ap.parse_args(argv)
    client = (DisabledLLM() if a.no_llm else client_from_env() if a.real_llm
              else ScriptedLLM(scripted_model))
    out = run(client, verbose=a.verbose)
    if a.json:
        print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
