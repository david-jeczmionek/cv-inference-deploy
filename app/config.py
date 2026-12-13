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


def env_list(name: str) -> List[str]:
    """Comma-separated setting, whitespace stripped and empty items dropped."""
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]
