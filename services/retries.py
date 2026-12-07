"""Ограниченные повторы временных ошибок без повторов SDK."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from services.exceptions import AppError

T = TypeVar("T")

RetryPredicate = Callable[[Exception], bool]
DelayFunc = Callable[[Exception, int], float]
Sleeper = Callable[[float], None]


def call_with_retry(
    operation: Callable[[], T],
    *,
    attempts: int,
    sleeper: Sleeper,
    is_retryable: RetryPredicate,
    delay_for: DelayFunc,
) -> T:
    """Вызвать операцию не более ``attempts`` раз.

    Ошибки приложения и неповторяемые ответы пробрасываются сразу.
    Повторяется только исключение, которое ``is_retryable`` признало временным.
    """

    if attempts < 1:
        raise ValueError("Количество попыток должно быть не меньше 1.")
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return operation()
        except AppError:
            raise
        except Exception as exc:
            last_error = exc
            if attempt >= attempts - 1 or not is_retryable(exc):
                raise
            sleeper(delay_for(exc, attempt))
    if last_error is None:
        raise RuntimeError("Повтор завершился без результата и без ошибки.")
    raise last_error


def retry_delay(exc: Exception, attempt: int, *, base: float = 0.5, cap: float = 8.0) -> float:
    """Экспоненциальная пауза с учётом заголовка Retry-After, если он есть."""

    hinted = _retry_after_seconds(exc)
    exponential = min(cap, base * (2**attempt))
    if hinted is None:
        return exponential
    return min(30.0, max(exponential, hinted))


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        headers = getattr(exc, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("retry-after") or headers.get("Retry-After")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        value = float(str(raw).strip())
    except ValueError:
        return None
    if value < 0:
        return None
    return value
