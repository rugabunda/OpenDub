"""Small logging helpers shared by the app and tests."""
from __future__ import annotations


def log_swallowed_once(seen: set, log_fn, where: str, exc: BaseException) -> bool:
    """Log a swallowed exception once per (context, type, message) through `log_fn`.

    Returns True when a new line was logged, False when the same failure was already seen.
    Logging failures are themselves ignored so cleanup paths cannot raise.
    """
    key = (where, type(exc).__name__, str(exc))
    if key in seen:
        return False
    seen.add(key)
    msg = str(exc).replace("\n", " ").strip() or type(exc).__name__
    try:
        log_fn(f"{where} failed: {msg[:180]}")
    except Exception:
        pass
    return True
