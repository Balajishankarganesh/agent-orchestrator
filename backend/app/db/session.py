from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import get_settings
from app.db.models import Base

_s = get_settings()
_kwargs = {"pool_pre_ping": True}
if _s.database_url.startswith("sqlite"):
    _kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
engine = create_engine(_s.database_url, **_kwargs)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope():
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def init_db(seed: bool = True) -> None:
    Base.metadata.create_all(engine)
    if seed:
        from app.db.seed import seed_demo_data

        seed_demo_data()
