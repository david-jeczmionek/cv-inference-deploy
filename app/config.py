"""Environment-variable parsing shared by app.main and app.model.

Every setting is optional. An empty value (``MAX_IMAGE_SIDE=`` in a copied
``.env``) means "use the default", and a value that cannot be parsed raises
at import time, so a typo stops the service at startup with a clear message
instead of changing behaviour silently.
"""

import os
from typing import List


def env_int(name: str, default: int, minimum: int = 1) -> int:
    """Integer setting; unset or empty means ``default``."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {raw!r}") from None
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {raw!r}")
    return value


def env_str(name: str, default: str = "") -> str:
    """String setting, whitespace stripped; unset or empty means ``default``."""
    return os.environ.get(name, "").strip() or default


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def env_bool(name: str, default: bool = False) -> bool:
    """Boolean setting (1/0, true/false, yes/no, on/off); empty means ``default``."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ValueError(f"{name} must be true or false, got {os.environ[name].strip()!r}")


def env_list(name: str) -> List[str]:
    """Comma-separated setting, whitespace stripped and empty items dropped."""
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]
