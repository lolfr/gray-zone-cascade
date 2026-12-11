# Design: deterministic first, the LLM last

This document describes how the cascade pattern is used in the author's home setup and the rules that came out of running it. Infrastructure details (hosts, addresses, credentials, message topics) are left out on purpose. What matters is the decision logic.

## 1. The common shape

Every pipeline below has the same structure:

1. **Normalise, then identify.** Text is NFC-normalised, lower-cased, stripped of tracking URLs and hashed with SHA-256. The same content seen twice is the same item: a re-ingestion, a retry, or a re-sent receipt that differs only in its tracking link.
2. **Rules that cannot be wrong, or that say nothing.** Mail threading headers, allow-lists of formats, blocklists, exact aliases and barcodes. When one of these rules applies, its decision is certain. When it does not apply, the rule abstains.
3. **Similarity with bands.** Lexical retrieval (SQLite FTS5 / BM25) followed by a fuzzy score. Above a high threshold the stage decides. In a middle band it hands *candidates* to the next stage. Below that it passes.
4. **An LLM restricted to the gray zone.** It classifies and does not generate. Its output is a JSON object constrained by a schema with an `enum`. It sees only reduced candidates, never the whole history. The code validates the answer again: label in the set, chosen id among the candidates shown, confidence above a floor, a daily call cap.
5. **An honest fallback.** `unknown`, `new incident`, `pending_human`. A person sees what is left, together with what the model proposed.

Every decision stores the stage that made it and its evidence. The per-stage distribution (the "funnel") is how thresholds are tuned.

All content that comes from third parties (mail, receipts) is processed by a **local** model only. The task is declared local-only in the model router, so it never falls back to a cloud model, even when the local one is down. In that case the LLM stage fails, the cascade falls back, and a retry loop picks the item up later.

## 2. Mail: one category per mail

The mail router is a domain-agnostic spine. It reads newly received mail, sorts each one into a category of a closed list of 13 (including `unknown`), and publishes it to the downstream services that declared an interest in that category: parcels, recruiting, health. A new consumer is one line in a registry file. The router knows no business rule.

Current production order:

```
reuse (already classified)  ->  global sender blocklist  ->  local LLM (13-label enum)
```

- Sender addresses masked by a "hide my email" relay are decoded before anything looks at them. Before this decoding was added, a scooter-rental receipt sent through the relay was classified as a parcel, because the classifier could not see the real sender.
- When classification fails (model unavailable, empty answer), the mail is logged as `error` and retried with exponential back-off, from 10 minutes up to 6 hours, ten attempts. The read cursor moves on anyway, so one mail that always breaks the model cannot block the ones behind it.
- An earlier version, `mail.py:LexiconStage`, put a scored rule stage before the LLM. The score is 0.40 for a known sender, plus 0.30 for a subject template, plus 0.30 for a structured field such as a tracking number. The stage decided only at ≥ 0.80, which in practice means all three signals agreeing. It ran in shadow next to the previous classifier and was not deployed as such.

### The shadow classifier

A second sorter runs in the **shadow** of the router. It is a 322M-parameter multilingual encoder fine-tuned on the author's own sorted mail folders. It answers the same closed question and returns a calibrated probability distribution, which the LLM's self-reported confidence is not.

Operational rules:

- It is called **after** the router's decision has been published. It changes nothing.
- Both verdicts are written side by side (`email_id`, model tag, input version, both labels, both confidences, latency).
- A failure opens a 10-minute circuit breaker, so a dead model does not add a timeout to every mail.
- The input given to the encoder is built by **one** shared function, used both for training and in the service (sender, subject truncated to 200 characters, excerpt to 500, the same as the LLM sees). Changing it bumps an input version, and the service refuses to load a model trained on another version. Without this rule, an offline score can describe a model that never saw production inputs.
- Its health check sends a canary mail through a real prediction and fails if the answer is not one of the labels. Answering HTTP is not enough to pass.

Every week a list of disagreements is produced, and the author marks who was right. Those marks are both the error measurement and the training data for the next version. Truth is the author's folders and marks, never the LLM.

What the measurements showed (figures in the README):

- The first fine-tuned version looked ready offline: 94 % accuracy on the 65 % of mail it decided at confidence ≥ 0.9. It was not ready in production: on review the LLM was right 96 times against 4. The test set was dominated by one category.
- The second version, trained on the reviewed disagreements, is better calibrated, but at a 0.9 threshold it decides 59 % of mail with 84 % accuracy. That is not enough to let it settle mail before the LLM.
- The cascade "encoder above threshold, LLM otherwise" therefore remains a hypothesis. The pattern made it possible to **measure** this without risk, because the shadow never decided anything.

## 3. Incidents: alerts and their resolutions

Events (mail today; notifications are planned) are correlated into incidents with a life cycle: `open → resolved`, and `reopened` when something new arrives after resolution. A "payment failed" alert and the later receipt are one incident.

```
gate 0  SHA-256 of normalised text                -> duplicate (nothing written)
gate 1  In-Reply-To/References -> known Message-ID -> attach
        >= 2 strong entities shared, 72 h window    -> attach
          (amount, card last-4, UUID, sender domain; one shared entity is never enough;
           personal-mailbox and bulk-sender domains do not count)
gate 2  FTS5 top-5 within 14 days, token_set_ratio
          >= 90 -> attach;  70..90 -> gray zone;  < 70 -> pass
          candidates whose card/id contradicts the event are removed BEFORE scoring
gate 3  local LLM, gray zone only, <= 3 reduced candidates, JSON schema,
        temperature 0, <= 20 calls/day
          kept only if relation in {update, duplicate}, confidence >= 0.6
          and incident_id is one of the candidates shown
fallback  new incident
```

- Events are immutable. An attachment can be undone by changing `incident_id`. Nothing is deleted.
- A filter at ingestion keeps marketing and job-alert mail out of the incident engine. Alert and resolution mail is always admitted. The filter works on the sender domain only, never on an ambiguous marker such as an unsubscribe link: under-filtering is preferred to over-filtering.
- The word "alert" was removed from the alert vocabulary, because "Job Alert" and "Price Alert" marketing mail was being admitted as incidents.
- The engine ran in shadow for five months. Over that period the LLM saw 17 % of stored events (figures in the README). The model's self-reported confidence was almost always ≈ 1.0. The real filter was the closed `relation` enum together with the candidate check.

## 4. Parcels: what may become a parcel

Three decisions, all deterministic first:

- **Is this string a tracking number?** A strict allow-list of carrier formats. "Rejected" is the abstention. The old approach (create first, filter later, catch-all carrier) produced 54 non-parcels in 69 rows. Format order matters: formats anchored on a country must be tried before the generic international postal format, which would otherwise swallow them.
- **Which carrier?** The format decides whether the number is accepted. The carrier named in the mail, extracted upstream, chooses among the formats that match, but it can never get a rejected number accepted. When the tracking API refuses a carrier, the next candidate is tried, up to a maximum number of attempts.
- **Is the purchase physical at all?** Merchant lists come first (groceries, train tickets), then the extractor's opinion if it belongs to the closed set, then a fail-**open** default of `physical`. A fake parcel closes itself after a delay; a real parcel that was never created disappears without trace.

When a parcel cannot be tracked at all, it goes through an escalation: quarantine, then an LLM agent that tries to attach it to a known order, then one question to the author during waking hours. The agent's verdict is applied only if **the code can verify the proof itself**. The link between the tracking number and the order number has to already exist in a single mail. The first, weaker version accepted three invented links on its first real run.

## 5. Till receipts: line to catalogue item

Receipt lines such as `CHOC NOIR 70% 100G` are mapped to generic catalogue items:

```
1 exact alias (label + shop)   2 barcode alias   3 fuzzy >= 0.90 with a 0.05 margin
4 grounded LLM (>= 0.80; may pick a candidate, create a new item, or ignore)
5 human review, in one batch per evening, with the model's proposal attached
```

- Gate 3 also gathers candidates from a public food-composition database. These may enrich a new item, but they never decide on their own: name matches there produce false friends.
- The first night's run created duplicates because gates 1–3 had run once on an empty catalogue and were never replayed. They are now **replayed against the live catalogue before every LLM call**. On the following replay, 4 of the 11 re-tried lines were resolved without the LLM.
- An item id outside the candidates is treated as an invention. An opaque label (an abbreviated brand name) can be matched wrongly at high confidence, which is one reason a human batch stays at the end.

## 6. Rules that generalise

1. **Abstaining is a first-class outcome.** Every stage can say "I don't know". The pipeline ends in an explicit fallback, never in a forced label.
2. **Order stages by reliability per cost, not by cleverness.** Hashes and allow-lists come before similarity, and similarity before the LLM.
3. **Close the output.** Use an enum in the schema and validate it again in code. Treat an out-of-set label as an abstention, never as a near-miss to coerce.
4. **The model designates, the code verifies.** Whatever the model claims (a candidate id, a link, a proof) must be checkable against data the code already has.
5. **Do not trust self-reported confidence.** Measure calibration (ECE, coverage at threshold, errors at ≥ 0.9) before letting any confidence gate a decision.
6. **Run new classifiers in the shadow first.** Their disagreements with the current one measure errors, provide labels for training, and cost nothing in production.
7. **Fail closed on errors, fail open on existence.** A broken stage passes the item on. A deterministic stage that cannot rule out a real parcel must not delete it.
8. **Keep the funnel.** Record which stage decided every item. That is the data for tuning thresholds, and it shows when a cheap stage starts drifting.
