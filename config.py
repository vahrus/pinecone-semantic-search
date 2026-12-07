"""Загрузка и проверка конфигурации без сетевых запросов."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from dotenv import dotenv_values

from services.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent
OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
ALLOWED_OPENROUTER_HOSTS = frozenset({"openrouter.ai", "eu.openrouter.ai"})
ALLOWED_PROVIDERS = frozenset({"openrouter", "openai"})
ALLOWED_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
REQUIRED_DIMENSION = 1536
INDEX_NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?$")
NAMESPACE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SECRET_PATTERN = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|pcsk_[A-Za-z0-9_\-]{8,}|Bearer\s+\S+)",
    re.IGNORECASE,
)

_ENV_KEYS = (
    "APP_NAME",
    "EMBEDDING_PROVIDER",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_EMBEDDING_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_EMBEDDING_MODEL",
    "EMBEDDING_DIMENSION",
    "EMBEDDING_BATCH_SIZE",
    "ALLOW_PAID_EMBEDDINGS",
    "PINECONE_API_KEY",
    "PINECONE_INDEX_NAME",
    "PINECONE_NAMESPACE",
    "PINECONE_CLOUD",
    "PINECONE_REGION",
    "PINECONE_METRIC",
    "PINECONE_BATCH_SIZE",
    "SEARCH_TOP_K",
    "SEARCH_MAX_TOP_K",
    "API_TIMEOUT_SECONDS",
    "API_MAX_RETRIES",
    "INDEX_READY_TIMEOUT_SECONDS",
    "INDEX_SYNC_TIMEOUT_SECONDS",
    "LOG_LEVEL",
)


@dataclass(frozen=True, repr=False)
class AppSettings:
    """Проверенные параметры приложения. Секреты не попадают в repr."""

    app_name: str
    env_file_present: bool
    embedding_provider: str
    embedding_api_key: str
    embedding_base_url: str
    embedding_model: str
    embedding_dimension: int
    embedding_batch_size: int
    allow_paid_embeddings: bool
    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_namespace: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_metric: str
    pinecone_batch_size: int
    search_top_k: int
    search_max_top_k: int
    api_timeout_seconds: float
    api_max_retries: int
    index_ready_timeout_seconds: float
    index_sync_timeout_seconds: float
    log_level: str
    project_root: Path
    dataset_path: Path
    queries_path: Path
    reports_dir: Path

    def __repr__(self) -> str:
        return (
            "AppSettings("
            f"provider={self.embedding_provider!r}, "
            f"model={self.embedding_model!r}, "
            f"index={self.pinecone_index_name!r}, "
            f"namespace={self.pinecone_namespace!r})"
        )

    def public_view(self) -> dict[str, object]:
        """Безопасное представление конфигурации без значений ключей."""

        return {
            "app_name": self.app_name,
            "env_file_present": self.env_file_present,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_base_url": self.embedding_base_url,
            "embedding_dimension": self.embedding_dimension,
            "embedding_api_key": "задан" if self.embedding_api_key else "не задан",
            "allow_paid_embeddings": self.allow_paid_embeddings,
            "pinecone_index_name": self.pinecone_index_name,
            "pinecone_namespace": self.pinecone_namespace,
            "pinecone_cloud": self.pinecone_cloud,
            "pinecone_region": self.pinecone_region,
            "pinecone_metric": self.pinecone_metric,
            "pinecone_api_key": "задан" if self.pinecone_api_key else "не задан",
            "search_top_k": self.search_top_k,
            "search_max_top_k": self.search_max_top_k,
            "log_level": self.log_level,
        }

    def require_embedding(self) -> None:
        """Проверить, что ключ выбранного провайдера задан."""

        if self.embedding_api_key:
            return
        variable = (
            "OPENROUTER_API_KEY"
            if self.embedding_provider == "openrouter"
            else "OPENAI_API_KEY"
        )
        if not self.env_file_present:
            raise ConfigurationError(
                "Файл .env не найден. Сетевые операции недоступны. "
                "Скопируйте .env.example в .env и заполните "
                f"{variable}. Второй ключ не требуется."
            )
        raise ConfigurationError(
            f"В конфигурации не заполнен {variable} для провайдера "
            f"{self.embedding_provider}. Ключ другого провайдера не используется."
        )

    def require_pinecone(self) -> None:
        """Проверить наличие ключа Pinecone."""

        if self.pinecone_api_key:
            return
        if not self.env_file_present:
            raise ConfigurationError(
                "Файл .env не найден. Подключение к Pinecone недоступно. "
                "Скопируйте .env.example в .env и заполните PINECONE_API_KEY."
            )
        raise ConfigurationError(
            "В конфигурации не заполнен PINECONE_API_KEY. "
            "Индекс не создаётся и данные не отправляются."
        )

    def secret_values(self) -> list[str]:
        """Вернуть непустые секреты для маскирования журналов."""

        return [value for value in (self.embedding_api_key, self.pinecone_api_key) if value]


def load_settings(
    *,
    root: Path | None = None,
    environ: Mapping[str, str] | None = None,
    env_file: Path | None = None,
) -> AppSettings:
    """Собрать настройки из .env и окружения.

    Отсутствующий файл .env не считается ошибкой: меню можно открыть,
    а сетевые операции блокируются отдельными проверками ключей.
    """

    project_root = (root or PROJECT_ROOT).resolve()
    file_path = env_file if env_file is not None else project_root / ".env"
    present = file_path.is_file()
    merged: dict[str, str] = {}
    if present:
        loaded = dotenv_values(file_path)
        for key, value in loaded.items():
            if key in _ENV_KEYS and value is not None:
                merged[key] = value
    source = os.environ if environ is None else environ
    for key in _ENV_KEYS:
        if key in source and source[key] is not None:
            merged[key] = str(source[key])

    provider = (merged.get("EMBEDDING_PROVIDER") or "openrouter").strip().lower()
    if provider not in ALLOWED_PROVIDERS:
        raise ConfigurationError(
            "EMBEDDING_PROVIDER должен быть openrouter или openai. "
            f"Получено: {provider}. Провайдер автоматически не переключается."
        )
    if provider == "openrouter":
        api_key = (merged.get("OPENROUTER_API_KEY") or "").strip()
        model = (
            merged.get("OPENROUTER_EMBEDDING_MODEL") or "openai/text-embedding-3-small"
        ).strip()
        base_url = (merged.get("OPENROUTER_BASE_URL") or DEFAULT_OPENROUTER_BASE_URL).strip()
        _validate_openrouter_url(base_url)
    else:
        api_key = (merged.get("OPENAI_API_KEY") or "").strip()
        model = (merged.get("OPENAI_EMBEDDING_MODEL") or "text-embedding-3-small").strip()
        base_url = OPENAI_BASE_URL
    if not model:
        raise ConfigurationError("Идентификатор embedding-модели не может быть пустым.")

    dimension = _positive_int(merged.get("EMBEDDING_DIMENSION"), "EMBEDDING_DIMENSION", 1536)
    if dimension != REQUIRED_DIMENSION:
        raise ConfigurationError(
            "EMBEDDING_DIMENSION должна быть 1536: это размерность "
            "text-embedding-3-small по умолчанию. Другая размерность создала бы "
            "несовместимое пространство векторов и автоматически не подменяется."
        )
    top_k_max = _positive_int(merged.get("SEARCH_MAX_TOP_K"), "SEARCH_MAX_TOP_K", 10)
    if top_k_max < 3 or top_k_max > 10:
        raise ConfigurationError(
            "SEARCH_MAX_TOP_K должен быть в диапазоне от 3 до 10, "
            "чтобы контрольная оценка Hit@3 оставалась сопоставимой."
        )
    top_k = _positive_int(merged.get("SEARCH_TOP_K"), "SEARCH_TOP_K", 3)
    if top_k > top_k_max:
        raise ConfigurationError(
            f"SEARCH_TOP_K={top_k} превышает SEARCH_MAX_TOP_K={top_k_max}."
        )

    metric = (merged.get("PINECONE_METRIC") or "cosine").strip().lower()
    if metric != "cosine":
        raise ConfigurationError(
            "PINECONE_METRIC должен быть cosine. Метрика автоматически не меняется."
        )
    index_name = (merged.get("PINECONE_INDEX_NAME") or "avahrus-knowledge").strip()
    if INDEX_NAME_PATTERN.fullmatch(index_name) is None:
        raise ConfigurationError(
            "PINECONE_INDEX_NAME должен содержать только строчные латинские буквы, "
            "цифры и дефисы и не начинаться с дефиса."
        )
    namespace = (merged.get("PINECONE_NAMESPACE") or "vpg02").strip()
    if NAMESPACE_PATTERN.fullmatch(namespace) is None:
        raise ConfigurationError(
            "PINECONE_NAMESPACE должен состоять из 1–64 символов: латиница, цифры, "
            "дефис или подчёркивание."
        )
    cloud = (merged.get("PINECONE_CLOUD") or "aws").strip().lower()
    if cloud not in {"aws", "gcp", "azure"}:
        raise ConfigurationError("PINECONE_CLOUD должен быть aws, gcp или azure.")
    region = (merged.get("PINECONE_REGION") or "us-east-1").strip()
    if not region:
        raise ConfigurationError("PINECONE_REGION не может быть пустым.")

    retries = _bounded_int(merged.get("API_MAX_RETRIES"), "API_MAX_RETRIES", 3, 0, 5)
    return AppSettings(
        app_name=(merged.get("APP_NAME") or "AVAHRUS Semantic Search").strip()
        or "AVAHRUS Semantic Search",
        env_file_present=present,
        embedding_provider=provider,
        embedding_api_key=api_key,
        embedding_base_url=base_url.rstrip("/"),
        embedding_model=model,
        embedding_dimension=dimension,
        embedding_batch_size=_bounded_int(
            merged.get("EMBEDDING_BATCH_SIZE"), "EMBEDDING_BATCH_SIZE", 10, 1, 100
        ),
        allow_paid_embeddings=_parse_bool(
            merged.get("ALLOW_PAID_EMBEDDINGS"), "ALLOW_PAID_EMBEDDINGS", False
        ),
        pinecone_api_key=(merged.get("PINECONE_API_KEY") or "").strip(),
        pinecone_index_name=index_name,
        pinecone_namespace=namespace,
        pinecone_cloud=cloud,
        pinecone_region=region,
        pinecone_metric=metric,
        pinecone_batch_size=_bounded_int(
            merged.get("PINECONE_BATCH_SIZE"), "PINECONE_BATCH_SIZE", 10, 1, 100
        ),
        search_top_k=top_k,
        search_max_top_k=top_k_max,
        api_timeout_seconds=_bounded_float(
            merged.get("API_TIMEOUT_SECONDS"), "API_TIMEOUT_SECONDS", 30, 1, 120
        ),
        api_max_retries=retries,
        index_ready_timeout_seconds=_bounded_float(
            merged.get("INDEX_READY_TIMEOUT_SECONDS"),
            "INDEX_READY_TIMEOUT_SECONDS",
            120,
            1,
            600,
        ),
        index_sync_timeout_seconds=_bounded_float(
            merged.get("INDEX_SYNC_TIMEOUT_SECONDS"),
            "INDEX_SYNC_TIMEOUT_SECONDS",
            120,
            1,
            600,
        ),
        log_level=_log_level(merged.get("LOG_LEVEL")),
        project_root=project_root,
        dataset_path=project_root / "data" / "knowledge_base.json",
        queries_path=project_root / "data" / "test_queries.json",
        reports_dir=project_root / "reports",
    )


def configure_logging(settings: AppSettings | None) -> None:
    """Настроить журнал и скрыть секреты, если они известны."""

    level_name = settings.log_level if settings is not None else "INFO"
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )
    secrets = settings.secret_values() if settings is not None else []
    redactor = _SecretRedactionFilter(secrets)
    root = logging.getLogger()
    root.addFilter(redactor)
    for handler in root.handlers:
        handler.addFilter(redactor)


class _SecretRedactionFilter(logging.Filter):
    """Заменяет известные ключи и типичные токены до записи в журнал."""

    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self._secrets = [item for item in secrets if item]

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = self._redact(str(record.msg))
        if record.args:
            record.args = tuple(
                self._redact(item) if isinstance(item, str) else item for item in record.args
            )
        return True

    def _redact(self, text: str) -> str:
        masked = _SECRET_PATTERN.sub("***", text)
        for secret in self._secrets:
            masked = masked.replace(secret, "***")
        return masked


def _validate_openrouter_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host not in ALLOWED_OPENROUTER_HOSTS:
        raise ConfigurationError(
            "OPENROUTER_BASE_URL должен указывать на https://openrouter.ai "
            "или https://eu.openrouter.ai. Ключ не отправляется на другой адрес."
        )


def _parse_bool(raw: str | None, name: str, default: bool) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "y", "да"}:
        return True
    if value in {"0", "false", "no", "n", "нет"}:
        return False
    raise ConfigurationError(f"{name} должен быть true или false.")


def _positive_int(raw: str | None, name: str, default: int) -> int:
    return _bounded_int(raw, name, default, 1, 10_000)


def _bounded_int(raw: str | None, name: str, default: int, low: int, high: int) -> int:
    if raw is None or str(raw).strip() == "":
        value = default
    else:
        try:
            value = int(str(raw).strip())
        except ValueError as exc:
            raise ConfigurationError(f"{name} должен быть целым числом.") from exc
    if value < low or value > high:
        raise ConfigurationError(f"{name} должен быть в диапазоне от {low} до {high}.")
    return value


def _bounded_float(
    raw: str | None,
    name: str,
    default: float,
    low: float,
    high: float,
) -> float:
    if raw is None or str(raw).strip() == "":
        value = float(default)
    else:
        try:
            value = float(str(raw).strip())
        except ValueError as exc:
            raise ConfigurationError(f"{name} должен быть числом.") from exc
    if value < low or value > high:
        raise ConfigurationError(f"{name} должен быть в диапазоне от {low} до {high}.")
    return value


def _log_level(raw: str | None) -> str:
    level = (raw or "INFO").strip().upper()
    if level not in ALLOWED_LOG_LEVELS:
        raise ConfigurationError(
            "LOG_LEVEL должен быть одним из: DEBUG, INFO, WARNING, ERROR, CRITICAL."
        )
    return level
