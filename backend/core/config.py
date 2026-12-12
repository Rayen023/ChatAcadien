"""Environment configuration helpers."""

from os import environ


def get_env_str(name: str, default: str | None = None) -> str | None:
    """Return a stripped environment variable value or default when missing/empty."""
    value = environ.get(name)
    if value is not None and value.strip():
        return value.strip()
    return default


def get_env_int(name: str, default: int, *, minimum: int | None = None) -> int:
    """Parse an integer environment variable with optional lower-bound validation."""
    raw = get_env_str(name)
    value = int(raw) if raw is not None else default
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def get_env_float(name: str, default: float, *, minimum: float | None = None) -> float:
    """Parse a float environment variable with optional lower-bound validation."""
    raw = get_env_str(name)
    value = float(raw) if raw is not None else default
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def get_env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    raw = get_env_str(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}
