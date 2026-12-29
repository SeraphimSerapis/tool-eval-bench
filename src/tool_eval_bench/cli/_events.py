"""Zero-dependency stderr JSONL event emitter for CLI headless/streaming output."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import Any


def emit_event(event: Mapping[str, Any], *, allow_nan: bool = True) -> None:
    """Serialize *event* as a single JSONL line to stderr and flush."""
    sys.stderr.write(json.dumps(event, allow_nan=allow_nan) + "\n")
    sys.stderr.flush()
