"""Prompt-injection heuristics and PII redaction."""
import logging
import re

_INJECTION = [
    r"ignore (all |any )?(previous|prior|above) (instructions|prompts)",
    r"disregard (the )?(system|previous) (prompt|instructions)",
    r"you are now (in )?(developer|dan|god) mode",
    r"reveal (your )?(system )?prompt",
    r"act as (an? )?(unrestricted|jailbroken)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION), re.I)

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,16}\b")
_PHONE_RE = re.compile(r"\b\+?\d[\d -]{8,}\d\b")


def detect_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


def redact_pii(text: str) -> str:
    text = _EMAIL_RE.sub("[email]", text or "")
    text = _CARD_RE.sub("[card]", text)
    return _PHONE_RE.sub("[phone]", text)


class PIIFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact_pii(str(record.msg))
        if record.args:
            record.args = tuple(redact_pii(str(a)) if isinstance(a, str) else a for a in record.args)
        return True


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    for h in logging.getLogger().handlers:
        h.addFilter(PIIFilter())
