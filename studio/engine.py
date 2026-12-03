from __future__ import annotations

from typing import Any, Callable


class LTX2StudioEngine:
    """Standalone inference adapter; UI code does not own model execution."""

    def __init__(self) -> None:
        self._implementation = None
        self._message = (
            "The web interface is ready. The standalone LTX-2 inference adapter "
            "is the next integration step; no generation is attempted yet."
        )

    def is_ready(self) -> bool:
        return self._implementation is not None

    def status_message(self) -> str:
        return self._message

    def generate(
        self,
        payload: dict[str, Any],
        settings: dict[str, Any],
        progress: Callable[[dict[str, Any]], None],
        cancel_event,
    ) -> dict[str, Any]:
        if self._implementation is None:
            raise RuntimeError(self._message)
        return self._implementation.generate(payload, settings, progress, cancel_event)
