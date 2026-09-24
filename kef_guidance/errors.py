"""Stable node errors and privacy-conscious local diagnostic events."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

PACKAGE_VERSION = "0.2.0"
logger = logging.getLogger("kef.comfyui")


class GuidanceError(ValueError):
    """A configuration failure suitable for presentation by a ComfyUI node."""

    def __init__(self, code: str, message: str, *, fix: str = "", **context: Any):
        self.code = code
        self.message = message
        self.fix = fix
        self.context = context
        super().__init__(f"{code}: {message}" + (f" {fix}" if fix else ""))
        log_event(logging.ERROR, code, message, fix=fix, **context)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.message,
            "fix": self.fix,
            "context": _safe_context(self.context),
        }


_CONTEXT_KEYS = frozenset(
    {
        "run_id",
        "node_id",
        "slot",
        "source_name",
        "sha256",
        "family",
        "variant",
        "expected",
        "actual",
        "field",
        "profile",
        "fix",
        "verification_status",
    }
)


def _safe_context(context: dict[str, Any]) -> dict[str, Any]:
    """Never stringify arbitrary objects (which may contain tensor/prompt data)."""

    def scalar(value: Any) -> Any:
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (tuple, list)):
            return [scalar(item) for item in value]
        return "<omitted>"

    return {key: scalar(value) for key, value in context.items() if key in _CONTEXT_KEYS}


def log_event(
    level: int, code: str, message: str, *, exc_info: bool = False, **context: Any
) -> None:
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "severity": logging.getLevelName(level),
        "code": code,
        "message": message,
        "package_version": PACKAGE_VERSION,
        **_safe_context(context),
    }
    logger.log(
        level,
        json.dumps(event, ensure_ascii=False),
        exc_info=exc_info,
        extra={"kef_event": event},
    )


class RunDiagnostics:
    """A caller-owned warning scope; no process-global suppression or telemetry."""

    def __init__(self, run_id: str | None = None, node_id: str | None = None):
        self.run_id, self.node_id = run_id, node_id
        self._seen: set[str] = set()
        self.warnings: list[dict[str, Any]] = []

    def warn(self, code: str, message: str, **context: Any) -> None:
        context = _safe_context(context)
        key = json.dumps([code, message, context], sort_keys=True)
        if key in self._seen:
            return
        self._seen.add(key)
        self.warnings.append({"code": code, "message": message, **context})
        log_event(
            logging.WARNING,
            code,
            message,
            run_id=self.run_id,
            node_id=self.node_id,
            **context,
        )
