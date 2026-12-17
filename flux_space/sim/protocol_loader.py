"""Load the repository's OpenPI msgpack protocol without importing CUDA/torch packages."""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = REPO_ROOT / "src" / "flux_action" / "serving" / "protocol.py"


@lru_cache(maxsize=1)
def load_repo_protocol() -> ModuleType:
    """Import ``src/flux_action/serving/protocol.py`` directly by path."""
    if not PROTOCOL_PATH.is_file():
        raise FileNotFoundError(f"Expected flux-action protocol module at {PROTOCOL_PATH}")
    spec = importlib.util.spec_from_file_location("flux_action_serving_protocol", PROTOCOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
