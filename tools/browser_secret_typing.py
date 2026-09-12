"""Opt-in, profile-aware secret resolution for browser input tools.

The model supplies only an exact allowlisted environment-variable name. Secret
values are resolved at execution time and must be redacted from every returned
backend payload before it can enter tool history or logs.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Mapping, Optional

from dotenv import dotenv_values

from hermes_constants import get_default_hermes_root, get_hermes_home
from utils import is_truthy_value

_ENV_SECRET_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")


def browser_env_secret_config() -> tuple[bool, set[str]]:
    """Return the merged opt-in flag and exact variable-name allowlist."""
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        browser_cfg = cfg.get("browser", {}) if isinstance(cfg, Mapping) else {}
    except Exception:
        return False, set()
    if not isinstance(browser_cfg, Mapping):
        return False, set()

    enabled = is_truthy_value(
        browser_cfg.get("allow_env_secret_typing"), default=False
    )
    raw_allowlist = browser_cfg.get("env_secret_allowlist", [])
    if not isinstance(raw_allowlist, list):
        return enabled, set()
    return enabled, {
        item
        for item in raw_allowlist
        if isinstance(item, str) and _ENV_SECRET_NAME_RE.fullmatch(item)
    }


def _dotenv_secret(name: str) -> Optional[str]:
    """Read active-profile then root ``.env`` without mutating ``os.environ``."""
    homes = (Path(get_hermes_home()), Path(get_default_hermes_root()))
    seen: set[Path] = set()
    for home in homes:
        try:
            path = (home / ".env").expanduser().resolve()
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            candidate = dotenv_values(path).get(name)
        except (OSError, ValueError):
            continue
        if candidate is not None:
            return str(candidate)
    return None


def resolve_browser_env_secret(name: str) -> tuple[Optional[str], Optional[str]]:
    """Resolve one exact allowlisted browser secret, returning a safe error."""
    normalized = name or ""
    if not _ENV_SECRET_NAME_RE.fullmatch(normalized):
        return None, "env_var must be an uppercase environment-variable name"

    enabled, allowlist = browser_env_secret_config()
    if not enabled:
        return None, "browser env-secret typing is disabled in config.yaml"
    if normalized not in allowlist:
        return None, f"env_var {normalized!r} is not in browser.env_secret_allowlist"

    # File precedence is explicit and profile-safe. In a multiplexed gateway,
    # os.environ may contain another profile's value, so it is only a fallback
    # after the active profile and root files have both missed.
    value = _dotenv_secret(normalized)
    if value is None:
        try:
            from agent.secret_scope import get_secret

            value = get_secret(normalized)
        except Exception:
            value = None
    if value is None and normalized in os.environ:
        # Backward-compatible shell/systemd export fallback for ordinary
        # single-profile processes. Multiplexed unscoped reads failed above.
        try:
            from agent.secret_scope import is_multiplex_active

            if not is_multiplex_active():
                value = os.environ.get(normalized)
        except Exception:
            value = os.environ.get(normalized)

    if value is None or value == "":
        return None, (
            f"env_var {normalized!r} is not set in the active profile, root "
            "Hermes .env, or process secret scope"
        )
    return str(value), None


def resolve_browser_env_secrets(
    names: object,
) -> tuple[dict[str, str], Optional[str]]:
    """Validate and resolve a list of exact names atomically."""
    if names is None:
        return {}, None
    if not isinstance(names, list):
        return {}, "env_vars must be a list of uppercase environment-variable names"

    resolved: dict[str, str] = {}
    for item in names:
        if not isinstance(item, str):
            return {}, "env_vars must contain only uppercase environment-variable names"
        name = item
        if name in resolved:
            continue
        value, error = resolve_browser_env_secret(name)
        if error is not None:
            return {}, error
        assert value is not None
        resolved[name] = value
    return resolved, None


def redact_browser_env_secrets(value: Any, secrets: Mapping[str, str]) -> Any:
    """Replace selected secret values recursively with stable safe markers."""
    if not secrets:
        return value
    if isinstance(value, str):
        redacted = value
        # Longest first prevents a shorter secret from partially masking a
        # longer one and leaving a suffix visible.
        for name, secret in sorted(
            secrets.items(), key=lambda item: len(item[1]), reverse=True
        ):
            if secret:
                redacted = redacted.replace(secret, f"<secret from {name}>")
        return redacted
    if isinstance(value, dict):
        return {
            key: redact_browser_env_secrets(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_browser_env_secrets(item, secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_browser_env_secrets(item, secrets) for item in value)
    return value
