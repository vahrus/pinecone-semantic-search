"""Клиент Embedding API для OpenRouter и OpenAI."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

from config import AppSettings
from services.exceptions import (
    EmbeddingAuthError,
    EmbeddingError,
    EmbeddingModelError,
    EmbeddingQuotaError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingValidationError,
    PaidOperationNotAllowedError,
)
from services.retries import call_with_retry, retry_delay
from services.schemas import ConnectionCheck, EmbeddingTestResult, ModelInfo, DEMO_TEXT

logger = logging.getLogger(__name__)

_OPENROUTER_PRICE_URL = "https://openrouter.ai/openai/text-embedding-3-small"
_OPENAI_PRICE_URL = "https://developers.openai.com/api/docs/models/text-embedding-3-small"
_KNOWN_PRICE = {
    ("openrouter", "openai/text-embedding-3-small"): (
        0.02,
        _OPENROUTER_PRICE_URL,
        "OpenRouter публикует цену $0.02 за 1 млн входных токенов модели "
        "openai/text-embedding-3-small. Это ставка, а не итоговая сумма операции. "
        "Контекст одного входа — до 8192 токенов, размерность по умолчанию — 1536.",
    ),
    ("openai", "text-embedding-3-small"): (
        0.02,
        _OPENAI_PRICE_URL,
        "OpenAI публикует цену $0.02 за 1 млн входных токенов модели "
        "text-embedding-3-small. Это ставка, а не итоговая сумма операции. "
        "Контекст одного входа — до 8192 токенов, размерность по умолчанию — 1536.",
    ),
}
_QUOTA_MARKERS = (
    "insufficient_quota",
    "insufficient quota",
    "insufficient credits",
    "credit balance",
    "billing",
    "payment required",
    "exceeded your current quota",
    "quota",
)


class EmbeddingClient:
    """Создаёт векторы через официальный OpenAI SDK.

    Для OpenRouter используется совместимый endpoint ``/embeddings``.
    Встроенные повторы SDK отключены: временные ошибки повторяет этот класс.
    """

    def __init__(
        self,
        settings: AppSettings,
        client: Any | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._client = client
        self._clock = clock
        self._sleeper = sleeper

    def get_model_info(self) -> ModelInfo:
        """Вернуть провайдера, модель, размерность и известную ставку."""

        key = (self.settings.embedding_provider, self.settings.embedding_model)
        known = _KNOWN_PRICE.get(key)
        if known is None:
            return ModelInfo(
                provider=self.settings.embedding_provider,
                model=self.settings.embedding_model,
                dimension=self.settings.embedding_dimension,
                cost_status="unknown",
                price_per_million_tokens_usd=None,
                price_note=(
                    "Стоимость этой модели в каталоге проекта не подтверждена "
                    "и не считается бесплатной."
                ),
                source_url="",
            )
        price, url, note = known
        return ModelInfo(
            provider=self.settings.embedding_provider,
            model=self.settings.embedding_model,
            dimension=self.settings.embedding_dimension,
            cost_status="known_paid",
            price_per_million_tokens_usd=price,
            price_note=note,
            source_url=url,
        )

    def describe_paid_call(self, action: str, request_count: int) -> str:
        """Текст для подтверждения до выполнения платных запросов."""

        info = self.get_model_info()
        source = info.source_url or "публичный источник для этой пары провайдер/модель не зафиксирован"
        return (
            f"Операция: {action}\n"
            f"Провайдер: {info.provider}\n"
            f"Модель: {info.model}\n"
            f"Размерность: {info.dimension}\n"
            f"Планируется запросов к Embedding API: {request_count}\n"
            f"Стоимость: {info.price_note}\n"
            f"Источник: {source}\n"
            "Итоговая сумма зависит от числа токенов и заранее не фиксируется."
        )

    def check_connection(self) -> ConnectionCheck:
        """Проверить ключ и каталог моделей, не создавая embedding."""

        self.settings.require_embedding()
        info = self.get_model_info()

        def operation() -> Any:
            return self._sdk().models.retrieve(self.settings.embedding_model)

        try:
            model = self._request(operation)
        except EmbeddingModelError:
            return ConnectionCheck(
                ok=True,
                provider=info.provider,
                model=info.model,
                model_visible=False,
                embedding_request_performed=False,
                detail=(
                    "Авторизация прошла, но каталог не подтвердил идентификатор модели. "
                    "Платный embedding не создавался."
                ),
            )
        model_id = getattr(model, "id", self.settings.embedding_model)
        logger.info("Каталог моделей ответил для провайдера %s", info.provider)
        return ConnectionCheck(
            ok=True,
            provider=info.provider,
            model=str(model_id),
            model_visible=True,
            embedding_request_performed=False,
            detail="Подключение к Embedding API подтверждено без создания вектора.",
        )

    def get_embedding(self, text: str, *, paid_confirmed: bool) -> list[float]:
        """Получить embedding одной фразы."""

        vectors = self.get_embeddings([text], paid_confirmed=paid_confirmed)
        return vectors[0]

    def get_embeddings(self, texts: Sequence[str], *, paid_confirmed: bool) -> list[list[float]]:
        """Получить embeddings пакета с сохранением порядка."""

        self.settings.require_embedding()
        self._ensure_paid_allowed(paid_confirmed)
        cleaned = [self._require_text(text) for text in texts]
        if not cleaned:
            raise EmbeddingValidationError("Список текстов для embedding пуст.")
        if len(cleaned) > self.settings.embedding_batch_size:
            raise EmbeddingValidationError(
                "Размер пакета превышает EMBEDDING_BATCH_SIZE="
                f"{self.settings.embedding_batch_size}. Разбейте тексты на части."
            )

        def operation() -> Any:
            return self._sdk().embeddings.create(
                model=self.settings.embedding_model,
                input=cleaned,
                dimensions=self.settings.embedding_dimension,
                encoding_format="float",
            )

        response = self._request(operation)
        return self._parse_response(response, len(cleaned))

    def validate_embedding(self, vector: Sequence[object]) -> list[float]:
        """Проверить размерность, числа и отклонить пустой или нулевой вектор."""

        if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
            raise EmbeddingValidationError("Embedding должен быть последовательностью чисел.")
        if len(vector) == 0:
            raise EmbeddingValidationError("Получен пустой вектор.")
        if len(vector) != self.settings.embedding_dimension:
            raise EmbeddingValidationError(
                "Фактическая размерность вектора "
                f"{len(vector)} не совпадает с настроенной "
                f"{self.settings.embedding_dimension}. Операция остановлена, "
                "чтобы не смешивать разные пространства embeddings."
            )
        numbers: list[float] = []
        for item in vector:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise EmbeddingValidationError("Вектор содержит нечисловое значение.")
            value = float(item)
            if not math.isfinite(value):
                raise EmbeddingValidationError("Вектор содержит NaN или Infinity.")
            numbers.append(value)
        if all(value == 0.0 for value in numbers):
            raise EmbeddingValidationError("Полностью нулевой вектор отклонён.")
        return numbers

    def run_demo(self, *, paid_confirmed: bool) -> EmbeddingTestResult:
        """Создать демонстрационный вектор учебной фразы."""

        started = self._clock()
        vector = self.get_embedding(DEMO_TEXT, paid_confirmed=paid_confirmed)
        elapsed = max(0.0, self._clock() - started)
        info = self.get_model_info()
        return EmbeddingTestResult(
            text=DEMO_TEXT,
            provider=info.provider,
            model=info.model,
            dimension=len(vector),
            preview=vector[:10],
            elapsed_seconds=elapsed,
            valid=True,
        )

    def _ensure_paid_allowed(self, paid_confirmed: bool) -> None:
        info = self.get_model_info()
        if not self.settings.allow_paid_embeddings:
            raise PaidOperationNotAllowedError(
                "ALLOW_PAID_EMBEDDINGS=false. Запрос к модели "
                f"{info.provider}/{info.model} заблокирован: "
                f"{info.price_note} Флаг автоматически не включается."
            )
        if not paid_confirmed:
            raise PaidOperationNotAllowedError(
                "Платная операция не подтверждена пользователем и не выполняется."
            )

    def _require_text(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingValidationError("Пустой текст нельзя преобразовать в embedding.")
        return text.strip()

    def _parse_response(self, response: Any, expected: int) -> list[list[float]]:
        data = getattr(response, "data", None)
        if not data:
            raise EmbeddingValidationError("Embedding API вернул пустой список векторов.")
        indexed: list[tuple[int, list[float]]] = []
        for position, item in enumerate(data):
            index = getattr(item, "index", position)
            raw = getattr(item, "embedding", None)
            if raw is None and isinstance(item, dict):
                index = item.get("index", position)
                raw = item.get("embedding")
            if not isinstance(index, int):
                raise EmbeddingValidationError("Ответ Embedding API не содержит корректный индекс.")
            if raw is None:
                raise EmbeddingValidationError("В ответе Embedding API отсутствует вектор.")
            indexed.append((index, self.validate_embedding(raw)))
        indexed.sort(key=lambda pair: pair[0])
        if len(indexed) != expected:
            raise EmbeddingValidationError(
                f"Число векторов ({len(indexed)}) не совпадает с числом текстов ({expected})."
            )
        expected_indexes = list(range(expected))
        actual_indexes = [index for index, _ in indexed]
        if actual_indexes != expected_indexes:
            raise EmbeddingValidationError(
                "Индексы ответа Embedding API не покрывают исходный пакет без пропусков."
            )
        return [vector for _, vector in indexed]

    def _request(self, operation: Callable[[], Any]) -> Any:
        try:
            return call_with_retry(
                operation,
                attempts=self.settings.api_max_retries + 1,
                sleeper=self._sleeper,
                is_retryable=self._is_retryable,
                delay_for=retry_delay,
            )
        except (
            EmbeddingError,
            EmbeddingAuthError,
            EmbeddingQuotaError,
            EmbeddingRateLimitError,
            EmbeddingTimeoutError,
            EmbeddingModelError,
            PaidOperationNotAllowedError,
        ):
            raise
        except Exception as exc:
            raise self._translate(exc) from exc

    def _sdk(self) -> Any:
        if self._client is not None:
            return self._client
        from openai import OpenAI

        headers = None
        if self.settings.embedding_provider == "openrouter":
            headers = {
                "HTTP-Referer": "https://avahrus.ru/",
                "X-Title": "AVAHRUS Semantic Search",
            }
        self._client = OpenAI(
            api_key=self.settings.embedding_api_key,
            base_url=self.settings.embedding_base_url,
            timeout=self.settings.api_timeout_seconds,
            max_retries=0,
            default_headers=headers,
        )
        return self._client

    def _is_retryable(self, exc: Exception) -> bool:
        kind = self._classify(exc)
        return kind in {"timeout", "connection", "rate_limit", "server"}

    def _translate(self, exc: Exception) -> EmbeddingError:
        kind = self._classify(exc)
        if kind == "auth":
            return EmbeddingAuthError(
                "Embedding API отклонил ключ. Проверьте ключ выбранного провайдера. "
                "Повторный запрос не выполняется."
            )
        if kind == "quota":
            return EmbeddingQuotaError(
                "Недостаточный баланс или исчерпана квота Embedding API. "
                "Повторный запрос не выполняется."
            )
        if kind == "rate_limit":
            return EmbeddingRateLimitError(
                "Embedding API временно ограничил частоту запросов. Попытки исчерпаны."
            )
        if kind == "timeout":
            return EmbeddingTimeoutError("Превышено время ожидания Embedding API.")
        if kind == "connection":
            return EmbeddingError("Сетевое соединение с Embedding API недоступно.")
        if kind == "model":
            return EmbeddingModelError(
                "Модель недоступна или идентификатор не принят Embedding API. "
                "Модель автоматически не заменяется."
            )
        if kind == "config":
            return EmbeddingModelError(
                "Embedding API отклонил параметры запроса. Конфигурация не изменяется автоматически."
            )
        return EmbeddingError("Embedding API вернул ошибку. Вектор не создан.")

    def _classify(self, exc: Exception) -> str:
        status = getattr(exc, "status_code", None)
        text = _error_text(exc)
        if status in {401, 403} or "invalid api key" in text or "authentication" in text:
            return "auth"
        if status == 402 or any(marker in text for marker in _QUOTA_MARKERS):
            if status == 429 and "rate limit" in text and "quota" not in text and "billing" not in text:
                return "rate_limit"
            return "quota"
        if status == 429 or "rate limit" in text:
            return "rate_limit"
        if status == 404 or "model_not_found" in text or "model not found" in text or "no such model" in text:
            return "model"
        if status in {400, 422}:
            return "config"
        name = type(exc).__name__.lower()
        if "timeout" in name or status == 408:
            return "timeout"
        if "connection" in name or "connect" in name:
            return "connection"
        if status in {500, 502, 503, 504}:
            return "server"
        return "other"


def _error_text(exc: Exception) -> str:
    parts = [str(exc), str(getattr(exc, "body", "")), str(getattr(exc, "code", ""))]
    return " ".join(parts).lower()
