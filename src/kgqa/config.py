"""YAML config loading with `base:` inheritance and ${VAR} interpolation.

${DATA_DIR}/${OUTPUT_DIR} come from kgqa.utils.paths; any other ${key} is looked up
among the config's own top-level scalar values, then in environment variables.
"""
import os
import re
from pathlib import Path
from typing import Any

import yaml

from .utils.paths import DATA_DIR, OUTPUT_DIR, REPO_ROOT

_VAR = re.compile(r"\$\{(\w+)\}")


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _interpolate(node: Any, scope: dict) -> Any:
    if isinstance(node, str):
        return _VAR.sub(lambda m: str(scope.get(m.group(1), os.environ.get(m.group(1), m.group(0)))), node)
    if isinstance(node, dict):
        return {k: _interpolate(v, scope) for k, v in node.items()}
    if isinstance(node, list):
        return [_interpolate(v, scope) for v in node]
    return node


def _load_raw(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        cfg = _merge(_load_raw(cfg.pop("base")), cfg)
    return cfg


def load_config(path: str | Path, **overrides: Any) -> dict:
    """Merge base -> child -> overrides first, then interpolate once (so overrides reach ${...})."""
    cfg = _merge(_load_raw(path), overrides)
    scope = {"DATA_DIR": DATA_DIR.as_posix(), "OUTPUT_DIR": OUTPUT_DIR.as_posix()}
    scope.update({k: v for k, v in cfg.items() if isinstance(v, (str, int, float))})
    cfg = _interpolate(cfg, scope)
    leftover = _VAR.findall(yaml.safe_dump(cfg))
    if leftover:
        raise KeyError(f"Unresolved config variables in {path}: {sorted(set(leftover))}")
    return cfg
