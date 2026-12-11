# gray-zone-cascade

[![tests](https://github.com/lolfr/gray-zone-cascade/actions/workflows/tests.yml/badge.svg)](https://github.com/lolfr/gray-zone-cascade/actions/workflows/tests.yml)

A small Python package for decision pipelines where cheap deterministic stages go first and an LLM is called only for the items they cannot settle (the gray zone). Its answer must be one label from a closed set, "unknown" is an allowed answer, and every decision records which stage made it.

The package is extracted from a personal home-automation setup, where this pattern sorts incoming mail, correlates alerts into incidents, filters parcel tracking numbers and maps till-receipt lines to a product catalogue. The production services depend on a database, a message bus and real mail. This repository keeps the decision logic, with the original code for the stages where it could be extracted, and replaces everything else with interfaces and synthetic data.

## Why this exists

Sending every item to an LLM costs latency, compute (here a local model on a shared machine) and accuracy:

- A large share of items is trivially decidable. Exact duplicates, mail threads, two strong shared entities (amount and card last-4), known tracking-number formats and aliases already seen can all be handled without a model, at no cost and with no error.
- An LLM asked an open question invents labels. One asked a closed question still answers with confidence. In production the model's self-reported confidence was close to 1.0 almost regardless of correctness (see Results), so its confidence score cannot be the only safeguard.
- A wrong confident decision is worse than no decision. A false incident merge or an invented parcel/order link is silent and has to be undone by hand. A missed one is just one more item to look at.

So each stage may decide or pass, and the pipeline ends in an honest fallback (`unknown`, `new`, `pending_human`) instead of a forced guess.

## What it demonstrates

- **Pluggable stages, explicit abstention.** A stage returns a `Decision`, an `Abstain(reason)` or `None`. An exception is recorded and treated as an abstention (fail-closed).
- **Constrained output.** Labels outside the declared set are rejected, never coerced. The LLM stage uses a JSON schema `enum` and validates the answer again in code. `unknown` is a valid answer.
- **Grounding enforced by code.** When the model picks among candidates (incidents, catalogue items), an id it was not shown is treated as an invention. When it claims a link (parcel ↔ order), the link must already exist in the data.
- **A per-item journal and a funnel.** You can see which stage decided, with what confidence and why the others passed. Thresholds are tuned from that distribution, not by guesswork.
- **Shadow comparison of two classifiers.** A second model runs after the primary decision and has no effect on it. A circuit breaker isolates it if it fails. Its disagreements with the primary are measured and arbitrated against a ground truth.
- **Promotion metrics.** Coverage and accuracy at a confidence threshold, ECE, and the count of errors made at confidence ≥ 0.9. These decide whether a cheaper classifier is good enough to become a cascade stage.

## Architecture

```mermaid
flowchart LR
    I[item] --> S0[exact hash<br/>SHA-256 of normalised text]
    S0 -- pass --> S1[deterministic rules<br/>threading, entities, allow-lists, aliases]
    S1 -- pass --> S2[lexical similarity<br/>SQLite FTS5 / BM25 + token_set_ratio]
    S2 -- gray zone --> S3[LLM<br/>closed enum, candidates only]
    S3 -- pass --> F[fallback<br/>unknown / new / pending_human]
    S0 & S1 & S2 & S3 -- decide --> D[Result<br/>label, decided_by, confidence, trace]
    D -. after the decision .-> SH[shadow classifier<br/>journaled, no effect]
```

```
grayzone/
  core.py        Cascade, Decision, Abstain, Result/trace, funnel, JSONL journal
  llm.py         LLM client interface: OpenAI-compatible, disabled, scripted;
                 LLMClassifierStage (enum, unknown, threshold, daily cap)
  shadow.py      ShadowRunner (circuit breaker), agreement and arbitration report
  metrics.py     ECE, coverage at threshold, confident errors
  text.py        normalisation + SHA-256 dedup key, token_set_ratio, relay de-munging
  domains/
    incidents.py alert/receipt correlation: gates 0-3 over SQLite FTS5 (ported service)
    entities.py  amount / card last-4 / UUID / domain extraction (ported)
    mail.py      mail routing: reuse -> blocklist -> scored lexicon -> LLM; NB shadow model
    parcels.py   tracking-number allow-list, purchase nature, proof check (ported)
    receipts.py  receipt line -> catalogue item: alias -> barcode -> fuzzy -> grounded LLM -> human
examples/        end-to-end demo on synthetic data
docs/DESIGN.md   how it is used in production, and what was learned
```

## Results from production

These figures come from the author's own services, read from their logs and databases in December 2026. They cover one person's mail and purchases, so they show how the system behaves in production. They are not benchmarks. The synthetic demo produces no meaningful numbers.

**Incident correlation** (shadow mode, 2026-07-05 to 2026-12-10, 3,142 stored events; exact duplicates stopped by gate 0 are not stored and therefore not counted):

| settled by | events | share |
|---|---:|---:|
| gate 1: threading / ≥ 2 shared strong entities | 236 | 7.5 % |
| gate 2: FTS5 + fuzzy score ≥ 90 | 461 | 14.7 % |
| gate 3: LLM, gray zone only | 298 | 9.5 % |
| no match → new incident | 2,147 | 68.3 % |

- The LLM was consulted for 537 events, 17.1 % of those stored, so 82.9 % never reached it. The design target was ≥ 80 % without the LLM.
- 298 of the 537 LLM verdicts were kept. The other 239 were rejected by the fail-closed rules ("new", "related", or one error).
- On its "new" verdicts the model reported a mean confidence of 0.997. The threshold did almost no filtering; the safeguard that worked was the closed `relation` enum.
- There is no ground truth for the whole shadow run. "Zero false attachment" was checked on the test fixtures and on real batches during development.

**Mail routing** (production, 2026-07-23 to 2026-12-11, 3,746 distinct mails):

- 401 mails (10.7 %) were dropped by the deterministic blocklist before any model call.
- The rest were classified by a local LLM restricted to 13 labels (a few reused an earlier classification of the same mail). The LLM chose `unknown` 9 times.
- 195 classification attempts failed (model unavailable, empty answer). All of those mails were classified on a later retry, so none stayed in the error state.

**Shadow classifier** (a fine-tuned 322M-parameter multilingual encoder running next to the LLM router):

| | v1 | v2 |
|---|---|---|
| offline test set | 366 recent mails | 788 mails, incl. recently hand-labelled ones |
| accuracy (zero-shot base → fine-tuned) | 0.615 → 0.855 | 0.547 → 0.685 |
| ECE after temperature calibration | 0.038 | 0.132 |
| at confidence ≥ 0.9: share decided / accuracy | 65 % / 94 % | 59 % / 84 % |
| production shadow: mails, agreement with the router | 266, 46.6 % | 1,602, 43.8 % |

- **The v1 offline score did not survive production.** 63 % of its test set came from a single category (parcel notifications). In its second week in production, 115 of 215 mails were disagreements. On review the owner sided with the LLM 96 times and with the encoder 4 times, and the encoder made 31 errors at confidence ≥ 0.9.
- **v2 was retrained on those corrections** and over three weeks of review the owner sided with the LLM 232 times, with the encoder 25 times, and with neither 28 times (290 disagreements out of 519 mails).
- **Its main remaining failure is a single category.** The encoder predicted `order_tracking` for receipts and marketplace messages, at confidence 0.95–1.0.
- **Agreement depends heavily on the category.** On v2 it reached 89 % on parcel mail (180/202) and 75 % on recruiting mail, but 39 % on advertising and 2 % on personal-admin mail.

**Outcome: the cheaper model was *not* promoted to a cascade stage.** "Encoder above a threshold, LLM otherwise" is still a measured hypothesis, not a deployment. The disagreement reviews produced about 1,290 labels for the next version.

**Parcels and receipts** (from the incident notes of those services):

- **Tracking numbers.** An earlier ingestion created parcels first and filtered them afterwards, with a catch-all carrier. 54 of its 69 rows were non-parcels (order ids, notification ids). The format allow-list in `parcels.py` replaced it.
- **Purchase nature.** On one day, 10 of 28 "parcels in transit" were not parcels at all: a digital stamp, mobile plans, a train ticket, grocery deliveries. This led to the deterministic nature stage with a fail-open default.
- **Parcel/order links.** The first version of the parcel ↔ order linking agent checked its proof too weakly. On its first real run it attached three parcels to unrelated orders, and the code accepted all three. Since then the link must already exist in a single mail (`link_is_proven`).
- **Receipt lines, first night.** 196 of 213 lines were resolved by the LLM gate, against a catalogue that was empty at the start. Because the earlier gates were not replayed, the model created 23 groups of duplicate items. Gates 1 and 3 are now replayed against the live catalogue before every LLM call. On the next replay of 11 pending lines, 8 were resolved, 4 of them without the LLM.
- **Receipt lines, human review.** Of 10 LLM proposals sent for review, 7 were right. The 3 wrong ones had the same confidence as the right ones, which is why low-confidence and ungrounded answers still go to a person.

## Running it

Python ≥ 3.10, standard library only. `rapidfuzz` is optional: without it, `token_set_ratio` uses a pure-Python implementation of the same definition, checked to give the same scores to within 1e-13.

```sh
python -m examples.demo          # offline; a scripted stand-in plays the LLM
python -m examples.demo -v       # + per-mail decisions
python -m examples.demo --no-llm # LLM disabled: the cascades still run and fall back
python -m pytest                 # 49 tests, no network access (urlopen is blocked)
```

To use a real model, point at any OpenAI-compatible endpoint (llama.cpp server, vLLM, Ollama, a hosted API):

```sh
GRAYZONE_LLM_URL=http://localhost:8080/v1 GRAYZONE_LLM_MODEL=my-model \
  python -m examples.demo --real-llm
```

A minimal cascade:

```python
from grayzone import Cascade, Decision, LLMClassifierStage, client_from_env

class KnownSender:
    name = "known_sender"
    def decide(self, mail, ctx):
        if mail["sender"].endswith("@bank.test"):
            return Decision("financial", 1.0)

labels = ["financial", "order_tracking", "unknown"]
llm = LLMClassifierStage(client_from_env(), labels, "Classify the mail.",
                         render=lambda m, ctx: m["subject"], daily_cap=200)
router = Cascade([KnownSender(), llm], labels=labels, fallback_label="unknown")
res = router.run({"sender": "x@shop.test", "subject": "Your parcel shipped"})
res.label, res.decided_by, [(s.stage, s.outcome, s.detail) for s in res.trace]
```

## Status and limitations

- **This is an extraction, not the production code.**
  - `incidents.py`, `entities.py`, the tracking allow-list and the nature stage are ported from the production services with minor changes: English, SQLite only, merchant lists replaced by synthetic names.
  - The receipt resolver is a condensed version of a larger service.
  - The scored lexicon stage of `mail.py` reproduces the scoring rule of an earlier regex-then-LLM mail classifier, which was evaluated in shadow mode and not deployed.
  - The production mail router itself runs reuse → blocklist → LLM.
- **The shadow model here is a toy.** The Naive Bayes classifier stands in for the production encoder, whose training code and weights are not included. It exists to show the interface: a probability distribution over the same closed label set.
- **Stubbed.** The database, message bus, secret distribution, the model router and the human question/answer channel are replaced by SQLite in memory, return values and the `LLMClient` interface.
- **Deferred decisions are not covered.** There is no asynchronous queue and no daily batch scheduling, and the human review queue is a list.
- **No production ground truth for incident correlation.** The figures above count decisions; they do not measure their correctness.

## License

Copyright (C) 2026 Laurent. Licensed under the GNU Affero General Public License v3.0 or later. See [LICENSE](LICENSE).
