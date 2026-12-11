"""Synthetic data for the end-to-end demo. Every sender, merchant, amount, card number
and tracking number below is invented; domains use the reserved ``.test`` /
``.example`` TLDs."""

# ── mail routing ───────────────────────────────────────────────────────────
LEXICON = {
    "senders": {
        "parcelpost.test": "order_tracking",
        "shop-a.test": "order_tracking",
        "bank-b.test": "financial",
        "clinic-c.test": "medical",
        "jobs-d.test": "recruitment",
        "promo-e.test": "commercial_pub",
    },
    "templates": {
        "order_tracking": [r"\b(shipped|out for delivery|delivered|your parcel)\b"],
        "financial": [r"\b(statement|payment received|invoice)\b"],
        "medical": [r"\b(lab results|appointment reminder)\b"],
        "service_security": [r"\b(verification code|new sign-in)\b"],
    },
    "fields": {
        "order_tracking": [r"\b1Z[A-Z0-9]{16}\b", r"\b[A-Z]{2}\d{9}FR\b"],
        "financial": [r"\b\d+[.,]\d{2}\s?(EUR|€)"],
        "medical": [r"\bref(?:erence)?\s?#?MED-\d+\b"],
    },
}
BLOCKLIST = ["spam-f.test"]

# (id, sender, subject, snippet, true label)
MAILS = [
    (1, "noreply@parcelpost.test", "Your parcel has shipped", "Tracking 1Z999AA10123456784, arriving Thursday.", "order_tracking"),
    (2, "noreply@parcelpost.test", "Out for delivery", "Your parcel XA123456789FR is out for delivery today.", "order_tracking"),
    (3, "orders@shop-a.test", "Order confirmation #A-1042", "Thanks for your order of a desk lamp.", "order_tracking"),
    (4, "alerts@bank-b.test", "Your monthly statement", "Statement available. Balance 1 204,50 EUR.", "financial"),
    (5, "alerts@bank-b.test", "Payment received", "We received your payment of 89,90 EUR.", "financial"),
    (6, "alerts@bank-b.test", "New sign-in to your account", "A new device signed in. Not you? Secure your account.", "service_security"),
    (7, "care@clinic-c.test", "Appointment reminder", "Reminder: appointment on Monday, reference MED-2231.", "medical"),
    (8, "care@clinic-c.test", "Your lab results are ready", "Log in to view your lab results, ref MED-2232.", "medical"),
    (9, "talent@jobs-d.test", "Interview invitation - Data Engineer", "We would like to schedule an interview next week.", "recruitment"),
    (10, "talent@jobs-d.test", "Application received", "Thank you for applying to the ML Engineer role.", "recruitment"),
    (11, "deals@promo-e.test", "48h flash sale: -40%", "Our biggest sale of the season starts now.", "commercial_pub"),
    (12, "deals@promo-e.test", "New arrivals you will love", "Discover the autumn collection.", "commercial_pub"),
    (13, "letters@weekly-g.test", "This week in robotics", "Our editorial picks: five long reads.", "newsletter_curated"),
    (14, "hello@spam-f.test", "You won a prize", "Claim your reward now.", "dropped"),
    (15, "security@cloud-h.test", "Your verification code", "Your verification code is 482913.", "service_security"),
    (16, "landlord@rent-i.test", "Rent receipt for November", "Please find attached the rent receipt.", "personal_admin"),
    (17, "friend@mail.example", "Dinner on Saturday?", "Are you free on Saturday evening?", "personal_social"),
    (18, "salon@care-j.test", "Booking confirmed", "Your haircut is booked for Friday 10:00.", "self_care_appointment"),
    # relayed sender: the relay hides the real domain until it is de-munged
    (19, "noreply_at_parcelpost_test_k3j9x_a1b2@relay.example.net", "Delivered", "Your parcel XB987654321FR was delivered.", "order_tracking"),
    # exact duplicate of mail 1 (re-ingestion): settled by "reuse"
    (20, "noreply@parcelpost.test", "Your parcel has shipped", "Tracking 1Z999AA10123456784, arriving Thursday.", "order_tracking"),
    (21, "billing@saas-k.test", "Invoice for your subscription", "Invoice INV-77, total 12,00 EUR.", "financial"),
    (22, "team@workplace-l.test", "Rota for next week", "The schedule for next week is attached.", "work"),
    (23, "orders@shop-a.test", "We are sorry", "An item of your order is delayed.", "order_tracking"),
    (24, "info@club-m.test", "Season kick-off", "Members are invited to the opening event.", "personal_social"),
    (25, "someone@unknown-o.test", "Quick question", "Could you call me back when you can?", "unknown"),
]

# Labelled examples used only to train the shadow classifier (disjoint from MAILS).
SHADOW_TRAIN = [
    ("noreply@parcelpost.test", "Parcel shipped", "your parcel is on its way tracking", "order_tracking"),
    ("orders@shop-a.test", "Order confirmed", "thanks for your order", "order_tracking"),
    ("noreply@parcelpost.test", "Delivered", "your parcel was delivered", "order_tracking"),
    ("alerts@bank-b.test", "Statement", "your statement balance eur", "financial"),
    ("billing@saas-k.test", "Invoice", "invoice total eur payment", "financial"),
    ("care@clinic-c.test", "Results", "lab results appointment doctor", "medical"),
    ("talent@jobs-d.test", "Interview", "interview role application recruiter", "recruitment"),
    ("deals@promo-e.test", "Sale", "sale discount new collection offer", "commercial_pub"),
    ("deals@promo-e.test", "Offer", "special offer save now", "commercial_pub"),
    ("letters@weekly-g.test", "Weekly picks", "editorial picks long reads", "newsletter_curated"),
    ("security@cloud-h.test", "Code", "verification code sign in", "service_security"),
    ("landlord@rent-i.test", "Rent", "rent receipt lease", "personal_admin"),
    ("friend@mail.example", "Weekend", "free on saturday dinner", "personal_social"),
]

# ── incidents ──────────────────────────────────────────────────────────────
# (subject, body, sender, occurred_at, message_id, refs)
EVENTS = [
    ("Payment failed", "Your payment of 49,00 € with card ••4242 failed.", "billing@saas-k.test",
     "2026-01-05T08:00:00", "<a1@saas-k.test>", None),
    ("Payment failed", "Your payment of 49,00 € with card ••4242 failed.", "billing@saas-k.test",
     "2026-01-05T08:00:00", "<a1@saas-k.test>", None),                       # re-ingested
    ("Re: Payment failed", "Following up on your failed payment.", "support@saas-k.test",
     "2026-01-05T10:00:00", "<a3@saas-k.test>", "<a1@saas-k.test>"),         # threading
    ("Receipt", "Receipt: 49,00 € paid with card ••4242. Thank you.", "billing@saas-k.test",
     "2026-01-05T11:00:00", "<a2@saas-k.test>", None),                       # entities -> resolves
    ("Unusual sign-in detected", "Unusual sign-in detected on your cloud account from a new browser",
     "security@cloud-h.test", "2026-01-06T09:00:00", "<b1@cloud-h.test>", None),
    ("Unusual sign-in detected", "Unusual sign-in detected on your cloud account from a new device",
     "security@cloud-h.test", "2026-01-06T10:00:00", "<b2@cloud-h.test>", None),   # fuzzy >= 90
    ("Access restored", "Unusual sign-in detected on your cloud account was reviewed and access restored",
     "security@cloud-h.test", "2026-01-06T15:00:00", "<b3@cloud-h.test>", None),   # gray zone -> LLM
    ("Payment failed", "Your February payment of 49,00 € with card ••4242 failed.", "billing@saas-k.test",
     "2026-02-10T08:00:00", "<a9@saas-k.test>", None),                       # same entities, 5 weeks later
    ("Storage almost full", "Your storage plan is 95% full.", "noreply@photos-n.test",
     "2026-01-07T09:00:00", "<c1@photos-n.test>", None),
]

# ── parcels ────────────────────────────────────────────────────────────────
# (raw tracking string, carrier named in the mail)
TRACKING = [
    ("1Z999AA10123456784", "UPS"),
    ("XA123456789FR", "Colissimo"),
    ("CE012345678DE", "DHL"),              # DHL family + German S10 format -> de_post
    ("1234567890123456", None),            # 16 digits = an order id, not a tracking number
    ("ORDER-55", "UPS"),                   # a hint can never rescue an unknown format
    ("00123456789012", None),              # 14 digits -> dpd
]
# (merchant, nature proposed by the upstream extractor)
PURCHASES = [("Freshmart", "physical"), ("RailCo", None), ("Gadget Store", "digital"),
             ("Gadget Store", "spaceship"), ("Bookshop", None)]

# ── receipts ───────────────────────────────────────────────────────────────
CATALOGUE = ["Dark chocolate", "Oat drink", "Greek yogurt", "Coffee capsules"]
RECEIPT_LINES = [
    {"label": "CHOC NOIR DARK CHOCOLATE 70% 100G", "shop": "Freshmart"},
    {"label": "OAT DRINK BARISTA 1L", "shop": "Freshmart"},
    {"label": "OAT DRINK BARISTA 1L", "shop": "Freshmart"},           # alias hit
    {"label": "GREEK YOGURT 0% 4X125G", "shop": "Corner Grocer", "ean": "0000000000017"},
    {"label": "COFFEE CAPS LUNGO X10", "shop": "Freshmart"},                  # gray -> LLM
    {"label": "BAG FOR LIFE", "shop": "Freshmart"},                    # LLM: ignore
    {"label": "XQZ 3T SF", "shop": "Corner Grocer"},               # opaque -> human
]
