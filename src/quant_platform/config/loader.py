"""Load YAML configuration files and apply environment overrides."""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from quant_platform.config.models import PlatformConfig
from quant_platform.exceptions import ConfigurationError
from quant_platform.utils.paths import find_project_root

ENV_PREFIX = "QUANT_PLATFORM__"


def load_environment_file(dotenv_path: Path | str | None = None) -> bool:
    """Load local .env values without overriding exported environment variables."""

    path = _resolve_dotenv_path(dotenv_path)
    if not path.exists():
        return False
    return load_dotenv(path, override=False)


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""

    if not path.exists():
        msg = f"Configuration file does not exist: {path}"
        raise ConfigurationError(msg)
    try:
        with path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        msg = f"Invalid YAML in {path}: {exc}"
        raise ConfigurationError(msg) from exc
    if not isinstance(loaded, dict):
        msg = f"Configuration file must contain a mapping: {path}"
        raise ConfigurationError(msg)
    return loaded


def deep_update(
    base: MutableMapping[str, Any],
    updates: Mapping[str, Any],
) -> MutableMapping[str, Any]:
    """Recursively merge updates into base and return base."""

    for key, value in updates.items():
        existing = base.get(key)
        if isinstance(existing, dict) and isinstance(value, Mapping):
            deep_update(existing, value)
        else:
            base[key] = value
    return base


def parse_env_value(raw_value: str) -> Any:
    """Parse environment values using YAML scalar/list semantics."""

    if raw_value == "":
        return ""
    try:
        return yaml.safe_load(raw_value)
    except yaml.YAMLError:
        return raw_value


def collect_environment_overrides(
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Collect QUANT_PLATFORM__ overrides as a nested dictionary."""

    source = os.environ if environ is None else environ
    overrides: dict[str, Any] = {}
    for key, raw_value in source.items():
        if not key.startswith(ENV_PREFIX):
            continue
        path = [part.lower() for part in key.removeprefix(ENV_PREFIX).split("__")]
        if not path or any(part == "" for part in path):
            msg = f"Invalid environment override key: {key}"
            raise ConfigurationError(msg)

        cursor: dict[str, Any] = overrides
        for part in path[:-1]:
            next_value = cursor.setdefault(part, {})
            if not isinstance(next_value, dict):
                msg = f"Conflicting environment override key: {key}"
                raise ConfigurationError(msg)
            cursor = next_value
        cursor[path[-1]] = parse_env_value(raw_value)
    return overrides


def load_config(
    config_dir: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> PlatformConfig:
    """Load all platform configuration files and validate the result."""

    root = find_project_root()
    resolved_config_dir = Path(config_dir) if config_dir is not None else root / "config"
    if environ is None:
        load_environment_file(root / ".env")
    payload: dict[str, Any] = {
        "settings": load_yaml_file(resolved_config_dir / "settings.yaml"),
        "strategy": load_yaml_file(resolved_config_dir / "strategy.yaml"),
        "risk": load_yaml_file(resolved_config_dir / "risk.yaml"),
        "logging": load_yaml_file(resolved_config_dir / "logging.yaml"),
    }
    deep_update(payload, collect_environment_overrides(environ))
    try:
        return PlatformConfig.model_validate(payload)
    except ValidationError as exc:
        msg = f"Configuration validation failed: {exc}"
        raise ConfigurationError(msg) from exc


def _resolve_dotenv_path(dotenv_path: Path | str | None = None) -> Path:
    """Resolve a file or directory argument to a .env path."""

    if dotenv_path is None:
        return find_project_root() / ".env"
    path = Path(dotenv_path)
    if path.is_dir():
        return path / ".env"
    return path
