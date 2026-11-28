from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "config.yaml", overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load YAML configuration and apply dotted-key overrides."""
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config = deepcopy(config)
    for dotted_key, value in (overrides or {}).items():
        node = config
        parts = dotted_key.split(".")
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise KeyError(f"Unknown configuration path: {dotted_key}")
            node = node[part]
        if parts[-1] not in node:
            raise KeyError(f"Unknown configuration path: {dotted_key}")
        node[parts[-1]] = value
    return config


def parse_cli_overrides(arguments: list[str]) -> dict[str, Any]:
    """Parse remaining --dotted.key value command-line arguments."""
    overrides: dict[str, Any] = {}
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if not token.startswith("--"):
            raise ValueError(f"Unexpected argument: {token}")
        key, separator, inline_value = token[2:].partition("=")
        if separator:
            raw_value = inline_value
        else:
            index += 1
            if index >= len(arguments):
                raise ValueError(f"Missing value for --{key}")
            raw_value = arguments[index]
        overrides[key] = yaml.safe_load(raw_value)
        index += 1
    return overrides
