from datetime import timedelta

from app.db.models import Charge, User, now
from app.db.session import session_scope

KB_DOCS = [
    ("kb-crash", "App crashes on launch: update to the latest version, clear the app cache (Settings > Storage > Clear cache), then reinstall if it still crashes. Logs are in Settings > Help > Export logs."),
    ("kb-login", "Cannot log in: use 'Forgot password' to reset it. Accounts lock for 15 minutes after 5 failed attempts. Check that your email is verified."),
    ("kb-slow", "App is slow or freezing: close background apps, switch off battery saver, and make sure you are on version 4.2 or later."),
    ("kb-billing", "Billing: subscriptions renew on the same date each month. Duplicate charges are refundable in full. Invoices are under Account > Billing."),
    ("kb-refund", "Refund policy: duplicate or erroneous charges are refunded to the original payment method in 5-7 business days. Refunds above $100 need manager approval."),
    ("kb-export", "Exporting data: go to Account > Data > Export. CSV and JSON formats are available and arrive by email within 10 minutes."),
]


def seed_kb() -> None:
    try:
        from app.memory.store import get_store

        store = get_store()
        for doc_id, text in KB_DOCS:
            store.upsert("support_kb", doc_id, text, {"kind": "kb"})
    except Exception:  # noqa: BLE001 - vector store optional at seed time
        pass


def seed_demo_data() -> None:
    seed_kb()  # idempotent; also repairs an index lost in an unclean shutdown
    with session_scope() as s:
        if s.query(User).count():
            return
        t = now()
        alice = User(email="alice@example.com", name="Alice Rao", plan="team")
        bob = User(email="bob@example.com", name="Bob Mehta", plan="pro")
        carol = User(email="carol@example.com", name="Carol Das", plan="free")
        s.add_all([alice, bob, carol])
        s.flush()
        s.add_all(
            [
                # Alice: duplicate $149 charge (above the approval threshold)
                Charge(id="ch_a1", user_id=alice.id, amount=149.0, description="Team plan - December", created_at=t - timedelta(days=2)),
                Charge(id="ch_a2", user_id=alice.id, amount=149.0, description="Team plan - December", created_at=t - timedelta(days=2, minutes=-3)),
                Charge(id="ch_a0", user_id=alice.id, amount=149.0, description="Team plan - November", created_at=t - timedelta(days=32)),
                # Bob: duplicate $29 charge (auto-refundable)
                Charge(id="ch_b1", user_id=bob.id, amount=29.0, description="Pro plan - December", created_at=t - timedelta(days=1)),
                Charge(id="ch_b2", user_id=bob.id, amount=29.0, description="Pro plan - December", created_at=t - timedelta(days=1, minutes=-1)),
                # Carol: clean history
                Charge(id="ch_c1", user_id=carol.id, amount=9.0, description="Add-on pack", created_at=t - timedelta(days=5)),
            ]
        )
