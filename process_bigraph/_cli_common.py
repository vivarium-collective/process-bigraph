"""Shared helpers for the process-bigraph CLI runners.

Small utilities used by both ``run_step`` and ``run_composite`` so their
identical implementations live in one place.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _write_json(path: str, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(value, fh, indent=2, default=repr)
