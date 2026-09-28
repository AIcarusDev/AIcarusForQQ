"""Shared press duration policy for mouse and keyboard input."""

import random
from typing import Annotated

from pydantic import Field, TypeAdapter


InputDelayMs = Annotated[
    int,
    Field(strict=True, ge=0, le=1000),
]
OptionalInputDelayMs = Annotated[
    InputDelayMs | None,
    Field(
        description=(
            "按下到松开的保持时长（毫秒），不是操作后的等待。"
            "省略或 null 时每次随机 80–120ms；0 表示立即松开。"
            "较长时长可能触发长按或连发。"
        ),
    ),
]
_DELAY_ADAPTER = TypeAdapter(InputDelayMs)


def resolve_input_delay(delay_ms: int | None) -> int:
    """Resolve once per gesture; validate even direct session callers."""
    if delay_ms is None:
        return random.randint(80, 120)
    return _DELAY_ADAPTER.validate_python(delay_ms)
