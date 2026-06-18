import re
from typing import Optional


def is_rate_limit_or_quota_error(error_text: str) -> bool:
    text = (error_text or "").lower()
    patterns = [
        "rate limit",
        "rate_limit",
        "quota",
        "429",
        "tokens per day",
        "tpm",
        "tpd",
        "too many requests",
    ]
    return any(p in text for p in patterns)


def extract_retry_after_seconds(error_text: str) -> Optional[int]:
    text = error_text or ""

    # Example: "Please try again in 1m43.5072s"
    m = re.search(r"try again in\s*(\d+)m([0-9]+(?:\.[0-9]+)?)s", text, re.IGNORECASE)
    if m:
        minutes = int(m.group(1))
        seconds = float(m.group(2))
        return int(minutes * 60 + seconds)

    # Example: "Please try again in 72.5s"
    s = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)s", text, re.IGNORECASE)
    if s:
        return int(float(s.group(1)))

    # Example: "Please try again in 2m"
    m_only = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)m", text, re.IGNORECASE)
    if m_only:
        return int(float(m_only.group(1)) * 60)

    return None


def user_friendly_error(error: Exception, stage: str = "operation") -> str:
    raw = str(error)

    if is_rate_limit_or_quota_error(raw):
        retry_s = extract_retry_after_seconds(raw)
        if retry_s is not None:
            return (
                f"Rate limit or quota reached during {stage}. "
                f"Please wait about {retry_s} seconds and retry."
            )
        return (
            f"Rate limit or quota reached during {stage}. "
            "Please wait a few minutes and retry."
        )

    return f"Request failed during {stage}: {raw}"
