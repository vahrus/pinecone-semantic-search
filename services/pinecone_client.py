"""Клиент Pinecone для документного serverless-индекса."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from config import AppSettings
from services.exceptions import (
    IndexConfigurationError,
    IndexNotReadyError,
    PineconeConnectionError,
)
from services.retries import call_with_retry, retry_delay
from services.schemas import (
    METADATA_FIELDS,
    PROJECT_MARKER,
    VECTOR_FIELD,
    IndexInfo,
    IndexStats,
    NamespaceInspection,
    StoredRecord,
    UpsertBatchResult,
    VectorRecord,
)

logger = logging.getLogger(__name__)

_STARTER_CLOUD = "aws"
_STARTER_REGION = "us-east-1"
_NAMESPACE_LIST_LIMIT = 1000


class PineconeClient:
    """Управляет индексом и namespace через актуальный SDK Pinecone 10.

    Новые индексы создаются как managed/serverless-документные индексы API
    2026-07. Запись и поиск выполняются через ``index.documents``. Классические
    ``upsert`` и ``query`` для такого индекса сервер отклоняет.
    Повторы SDK отключены.
    """

    def __init__(
        self,
        settings: AppSettings,
        client: Any | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._client = client
        self._index: Any | None = None
        self._clock = clock
        self._sleeper = sleeper

    def check_connection(self) -> list[str]:
        """Проверить ключ списком индексов, не создавая ресурсы."""

        self.settings.require_pinecone()
        names = self.list_indexes()
        logger.info("Pinecone доступен, индексов в проекте: %s", len(names))
        return names

    def list_indexes(self) -> list[str]:
        """Вернуть имена индексов текущего проекта."""

        self.settings.require_pinecone()

        def operation() -> list[str]:
            return [item.name for item in self._sdk().indexes.list()]

        return self._request(operation)

    def index_exists(self) -> bool:
        """Проверить, существует ли настроенный индекс."""

        self.settings.require_pinecone()

        def operation() -> bool:
            return bool(self._sdk().indexes.exists(self.settings.pinecone_index_name))

        return self._request(operation)

    def create_index(self, *, confirmed: bool) -> IndexInfo:
        """Создать индекс после подтверждения либо переиспользовать существующий.

        Существующий индекс не удаляется и не создаётся повторно. При другом
        регионе у уже созданного индекса возвращается предупреждение.
        """

        self.settings.require_pinecone()
        if self.index_exists():
            info = self.wait_until_ready()
            self._validate_shape(info)
            warning = self._region_warning(info)
            logger.info("Индекс %s уже существует и будет переиспользован", info.name)
            return IndexInfo(
                name=info.name,
                dimension=info.dimension,
                metric=info.metric,
                cloud=info.cloud,
                region=info.region,
                ready=info.ready,
                created=False,
                warning=warning,
            )
        if not confirmed:
            raise IndexConfigurationError(
                "Индекс отсутствует. Создание облачного ресурса требует "
                "подтверждения и не выполняется автоматически."
            )
        self._ensure_starter_compatible()
        try:
            self._sdk().indexes.create(
            name=self.settings.pinecone_index_name,
            schema={
                "fields": {
                    VECTOR_FIELD: {
                        "type": "dense_vector",
                        "dimension": self.settings.embedding_dimension,
                        "metric": self.settings.pinecone_metric,
                    }
                }
            },
            deployment={
                "deployment_type": "managed",
                "cloud": self.settings.pinecone_cloud,
                "region": self.settings.pinecone_region,
            },
            read_capacity={"mode": "OnDemand"},
            tags={"project": PROJECT_MARKER, "course": "vpg02"},
            timeout=-1,
        )
        except Exception as exc:
            raise _translate(exc) from exc
        logger.info("Запрос на создание индекса %s принят", self.settings.pinecone_index_name)
        info = self.wait_until_ready()
        self._validate_shape(info)
        return IndexInfo(
            name=info.name,
            dimension=info.dimension,
            metric=info.metric,
            cloud=info.cloud,
            region=info.region,
            ready=True,
            created=True,
            warning=None,
        )

    def wait_until_ready(self) -> IndexInfo:
        """Дождаться состояния Ready в пределах таймаута."""

        self.settings.require_pinecone()
        deadline = self._clock() + self.settings.index_ready_timeout_seconds
        last = self._describe()
        while not last.ready:
            if self._clock() >= deadline:
                raise IndexNotReadyError(
                    f"Индекс {self.settings.pinecone_index_name} не перешёл в состояние "
                    f"Ready за {self.settings.index_ready_timeout_seconds:.0f} с. "
                    "Создание не считается завершённым."
                )
            remaining = deadline - self._clock()
            self._sleeper(min(2.0, max(0.0, remaining)))
            last = self._describe()
        return last

    def connect_to_index(self) -> Any:
        """Подключиться к индексу после проверки размерности и метрики."""

        self.settings.require_pinecone()
        if not self.index_exists():
            raise IndexConfigurationError(
                f"Индекс {self.settings.pinecone_index_name} не найден. "
                "Сначала создайте его. Автоматическое создание без подтверждения не выполняется."
            )
        info = self._describe()
        self._validate_shape(info)
        if not info.ready:
            info = self.wait_until_ready()
            self._validate_shape(info)
        self._index = self._sdk().index(self.settings.pinecone_index_name)
        return self._index

    def validate_index(self) -> IndexInfo:
        """Проверить размерность, метрику и поле ``values`` существующего индекса."""

        info = self._describe()
        self._validate_shape(info)
        return info

    def upsert_vectors(self, records: Sequence[VectorRecord]) -> UpsertBatchResult:
        """Пакетно записать документы только в настроенный namespace."""

        if not records:
            return UpsertBatchResult(accepted=0, failed_ids=[], timed_out=False)
        documents = [record.as_document() for record in records]

        def operation() -> Any:
            return self._data().documents.batch_upsert(
                namespace=self.settings.pinecone_namespace,
                documents=documents,
                batch_size=self.settings.pinecone_batch_size,
                show_progress=False,
                timeout=self.settings.api_timeout_seconds,
                total_timeout=self.settings.index_sync_timeout_seconds,
            )

        result = self._request(operation)
        failed_ids = _failed_ids(result)
        accepted = int(getattr(result, "successful_item_count", len(records) - len(failed_ids)))
        timed_out = bool(getattr(result, "timed_out", False))
        logger.info(
            "Пакетная запись в namespace %s: принято %s, ошибок %s",
            self.settings.pinecone_namespace,
            accepted,
            len(failed_ids),
        )
        return UpsertBatchResult(accepted=accepted, failed_ids=failed_ids, timed_out=timed_out)

    def fetch_vector(self, record_id: str) -> StoredRecord | None:
        """Прочитать одну запись по ID без возврата числового вектора."""

        found = self.fetch_records([record_id])
        return found.get(record_id)

    def fetch_records(self, record_ids: Sequence[str]) -> dict[str, StoredRecord]:
        """Прочитать метаданные записей пакетами."""

        unique_ids = [record_id for record_id in dict.fromkeys(record_ids) if record_id]
        collected: dict[str, StoredRecord] = {}
        step = max(1, self.settings.pinecone_batch_size)
        for offset in range(0, len(unique_ids), step):
            chunk = unique_ids[offset : offset + step]
            response = self._request(lambda ids=chunk: self._fetch(ids))
            documents = getattr(response, "documents", {}) or {}
            items = documents.items() if isinstance(documents, dict) else []
            for doc_id, document in items:
                collected[str(doc_id)] = _stored_from_document(str(doc_id), document)
        return collected

    def search_vectors(
        self,
        vector: Sequence[float],
        top_k: int,
        category: str | None = None,
    ) -> list[dict[str, object]]:
        """Найти ближайшие документы. Значения векторов в ответ не запрашиваются."""

        if len(vector) != self.settings.embedding_dimension:
            raise IndexConfigurationError(
                "Размерность вектора запроса не совпадает с индексом. Поиск остановлен."
            )
        from pinecone import DenseVectorQuery

        filter_expr = {"category": {"$eq": category}} if category else None

        def operation() -> Any:
            return self._data().documents.search(
                namespace=self.settings.pinecone_namespace,
                top_k=top_k,
                score_by=[DenseVectorQuery(field=VECTOR_FIELD, values=list(vector))],
                include_fields=list(METADATA_FIELDS),
                filter=filter_expr,
            )

        response = self._request(operation)
        matches = getattr(response, "matches", []) or []
        rows: list[dict[str, object]] = []
        for match in matches:
            rows.append(
                {
                    "id": _doc_id(match),
                    "score": float(_doc_score(match)),
                    "text": str(_doc_field(match, "text", "") or ""),
                    "category": str(_doc_field(match, "category", "") or ""),
                    "source": str(_doc_field(match, "source", "") or ""),
                }
            )
        return rows

    def get_index_stats(self) -> IndexStats:
        """Получить счётчики индекса и текущего namespace."""

        def operation() -> Any:
            return self._data().describe_index_stats()

        stats = self._request(operation)
        total = int(getattr(stats, "total_vector_count", 0) or 0)
        dimension = getattr(stats, "dimension", None)
        if dimension is None:
            dimension = self._describe().dimension
        return IndexStats(
            index_name=self.settings.pinecone_index_name,
            dimension=int(dimension) if dimension is not None else None,
            total_vector_count=total,
            namespace=self.settings.pinecone_namespace,
            namespace_vector_count=_namespace_count(stats, self.settings.pinecone_namespace),
            metric=self.settings.pinecone_metric,
        )

    def inspect_namespace(self) -> NamespaceInspection:
        """Отличить записи проекта от посторонних данных namespace."""

        stats = self.get_index_stats()
        if stats.namespace_vector_count <= 0:
            return NamespaceInspection(vector_count=0, ids=[], foreign_ids=[], readable=True)
        ids: list[str] = []
        for record in self._data().documents.list(namespace=self.settings.pinecone_namespace):
            record_id = record if isinstance(record, str) else getattr(record, "id", "")
            if record_id:
                ids.append(str(record_id))
            if len(ids) > _NAMESPACE_LIST_LIMIT:
                return NamespaceInspection(
                    vector_count=stats.namespace_vector_count,
                    ids=ids,
                    foreign_ids=[],
                    readable=False,
                )
        if not ids:
            return NamespaceInspection(
                vector_count=stats.namespace_vector_count,
                ids=[],
                foreign_ids=[],
                readable=False,
            )
        stored = self.fetch_records(ids)
        foreign = [
            record_id
            for record_id in ids
            if record_id not in stored or stored[record_id].project != PROJECT_MARKER
        ]
        return NamespaceInspection(
            vector_count=stats.namespace_vector_count,
            ids=ids,
            foreign_ids=foreign,
            readable=True,
        )

    def wait_until_synced(self, record_ids: Sequence[str]) -> list[str]:
        """Дождаться появления ID. При таймауте вернуть только подтверждённые."""

        pending = [record_id for record_id in dict.fromkeys(record_ids) if record_id]
        confirmed: list[str] = []
        deadline = self._clock() + self.settings.index_sync_timeout_seconds
        while pending:
            found = set(self.fetch_records(pending))
            confirmed.extend(record_id for record_id in pending if record_id in found)
            pending = [record_id for record_id in pending if record_id not in found]
            if not pending:
                return confirmed
            if self._clock() >= deadline:
                logger.warning(
                    "Синхронизация namespace %s не завершилась, не подтверждено: %s",
                    self.settings.pinecone_namespace,
                    len(pending),
                )
                return confirmed
            remaining = deadline - self._clock()
            self._sleeper(min(2.0, max(0.0, remaining)))
        return confirmed

    def describe_create_plan(self) -> str:
        """Параметры ресурса, который будет создан после подтверждения."""

        return (
            f"Имя: {self.settings.pinecone_index_name}\n"
            "Тип вектора: dense\n"
            f"Поле вектора: {VECTOR_FIELD}\n"
            f"Размерность: {self.settings.embedding_dimension}\n"
            f"Метрика: {self.settings.pinecone_metric}\n"
            "Тип индекса: serverless (managed, read capacity OnDemand)\n"
            f"Cloud: {self.settings.pinecone_cloud}\n"
            f"Region: {self.settings.pinecone_region}\n"
            f"Namespace для данных: {self.settings.pinecone_namespace}\n"
            "Тариф Starter подтверждённо допускает serverless-индекс в aws/us-east-1. "
            "Регион, облако и тариф автоматически не меняются. "
            "Удаление индекса в приложении не реализовано."
        )

    def _describe(self) -> IndexInfo:
        def operation() -> Any:
            return self._sdk().indexes.describe(self.settings.pinecone_index_name)

        description = self._request(operation)
        return _index_info(description, self.settings, created=False)

    def _validate_shape(self, info: IndexInfo) -> None:
        if info.dimension != self.settings.embedding_dimension:
            raise IndexConfigurationError(
                f"У индекса {info.name} размерность {info.dimension}, а в конфигурации "
                f"{self.settings.embedding_dimension}. Индекс не удаляется и не пересоздаётся."
            )
        if info.metric.lower() != self.settings.pinecone_metric:
            raise IndexConfigurationError(
                f"У индекса {info.name} метрика {info.metric}, а в конфигурации "
                f"{self.settings.pinecone_metric}. Индекс не удаляется и не пересоздаётся."
            )

    def _ensure_starter_compatible(self) -> None:
        cloud = self.settings.pinecone_cloud
        region = self.settings.pinecone_region
        if cloud == _STARTER_CLOUD and region == _STARTER_REGION:
            return
        raise IndexConfigurationError(
            "Бесплатный тариф Starter позволяет создавать serverless-индексы только "
            f"в {_STARTER_CLOUD}/{_STARTER_REGION}. В конфигурации указано {cloud}/{region}. "
            "Регион и тариф автоматически не меняются. Создание индекса остановлено. "
            "Источник: документация Pinecone по регионам и тарифу Starter."
        )

    def _region_warning(self, info: IndexInfo) -> str | None:
        if (
            info.cloud == self.settings.pinecone_cloud
            and info.region == self.settings.pinecone_region
        ):
            return None
        return (
            f"Существующий индекс расположен в {info.cloud}/{info.region}, "
            f"конфигурация указывает {self.settings.pinecone_cloud}/{self.settings.pinecone_region}. "
            "Индекс переиспользуется и не пересоздаётся."
        )

    def _fetch(self, record_ids: Sequence[str]) -> Any:
        return self._data().documents.fetch(
            namespace=self.settings.pinecone_namespace,
            ids=list(record_ids),
            include_fields=list(METADATA_FIELDS),
        )

    def _data(self) -> Any:
        if self._index is None:
            self.connect_to_index()
        return self._index

    def _sdk(self) -> Any:
        if self._client is not None:
            return self._client
        from pinecone import Pinecone, RetryConfig

        self._client = Pinecone(
            api_key=self.settings.pinecone_api_key,
            timeout=self.settings.api_timeout_seconds,
            retry_config=RetryConfig(max_retries=0),
            source_tag="avahrus-semantic-search",
        )
        return self._client

    def _request(self, operation: Callable[[], Any]) -> Any:
        try:
            return call_with_retry(
                operation,
                attempts=self.settings.api_max_retries + 1,
                sleeper=self._sleeper,
                is_retryable=_is_retryable,
                delay_for=retry_delay,
            )
        except (IndexConfigurationError, IndexNotReadyError, PineconeConnectionError):
            raise
        except Exception as exc:
            raise _translate(exc) from exc


def _index_info(description: Any, settings: AppSettings, *, created: bool) -> IndexInfo:
    schema = getattr(description, "schema", None)
    fields = getattr(schema, "fields", None)
    if fields is None and isinstance(schema, dict):
        fields = schema.get("fields")
    field = None
    if isinstance(fields, dict):
        field = fields.get(VECTOR_FIELD)
    if field is None:
        raise IndexConfigurationError(
            f"В индексе нет dense-поля {VECTOR_FIELD}. "
            "Индекс не удаляется и не пересоздаётся."
        )
    field_type = _read(field, "type", "dense_vector")
    if str(field_type) not in {"dense_vector", "DenseVectorField"}:
        raise IndexConfigurationError(
            f"Поле {VECTOR_FIELD} имеет тип {field_type}, ожидается dense_vector."
        )
    dimension = _read(field, "dimension", getattr(description, "dimension", None))
    metric = _read(field, "metric", getattr(description, "metric", None))
    if dimension is None or metric is None:
        raise IndexConfigurationError(
            "Не удалось прочитать размерность и метрику индекса. Операция остановлена."
        )
    deployment = getattr(description, "deployment", None)
    cloud = str(_read(deployment, "cloud", settings.pinecone_cloud))
    region = str(_read(deployment, "region", settings.pinecone_region))
    status = getattr(description, "status", None)
    ready = bool(_read(status, "ready", False))
    return IndexInfo(
        name=str(getattr(description, "name", settings.pinecone_index_name)),
        dimension=int(dimension),
        metric=str(metric).lower(),
        cloud=cloud,
        region=region,
        ready=ready,
        created=created,
    )


def _stored_from_document(record_id: str, document: Any) -> StoredRecord:
    raw_dimension = _doc_field(document, "embedding_dimension", None)
    dimension: int | None
    try:
        dimension = int(raw_dimension) if raw_dimension is not None else None
    except (TypeError, ValueError):
        dimension = None
    return StoredRecord(
        id=record_id,
        text=str(_doc_field(document, "text", "") or ""),
        category=str(_doc_field(document, "category", "") or ""),
        source=str(_doc_field(document, "source", "") or ""),
        embedding_model=str(_doc_field(document, "embedding_model", "") or ""),
        embedding_provider=str(_doc_field(document, "embedding_provider", "") or ""),
        embedding_dimension=dimension,
        project=str(_doc_field(document, "project", "") or ""),
    )


def _failed_ids(result: Any) -> list[str]:
    items = getattr(result, "failed_items", []) or []
    failed: list[str] = []
    for item in items:
        if isinstance(item, dict):
            record_id = item.get("_id") or item.get("id")
        else:
            record_id = getattr(item, "id", None) or getattr(item, "_id", None)
        if record_id:
            failed.append(str(record_id))
    return failed


def _namespace_count(stats: Any, namespace: str) -> int:
    namespaces = getattr(stats, "namespaces", {}) or {}
    if not isinstance(namespaces, dict):
        return 0
    summary = namespaces.get(namespace)
    if summary is None:
        return 0
    if isinstance(summary, dict):
        return int(summary.get("vector_count", 0) or 0)
    return int(getattr(summary, "vector_count", 0) or 0)


def _doc_id(document: Any) -> str:
    if isinstance(document, dict):
        return str(document.get("id") or document.get("_id") or "")
    return str(getattr(document, "id"))


def _doc_score(document: Any) -> float:
    if isinstance(document, dict):
        return float(document.get("score", document.get("_score", 0.0)) or 0.0)
    score = getattr(document, "score", None)
    return float(score or 0.0)


def _doc_field(document: Any, name: str, default: Any) -> Any:
    if isinstance(document, dict):
        return document.get(name, default)
    getter = getattr(document, "get", None)
    if callable(getter):
        try:
            return getter(name, default)
        except TypeError:
            value = getter(name)
            return default if value is None else value
    return getattr(document, name, default)


def _read(obj: Any, name: str, default: Any) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()
    if status in {401, 403, 400, 402, 404, 422}:
        return False
    if "unauthorized" in name or "forbidden" in name or "notfound" in name:
        return False
    if status in {408, 429, 500, 502, 503, 504}:
        return True
    return "timeout" in name or "connection" in name


def _translate(exc: Exception) -> PineconeConnectionError | IndexConfigurationError:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if status in {401, 403} or "unauthorized" in name or "forbidden" in name:
        return PineconeConnectionError(
            "Pinecone отклонил ключ или права доступа. Повтор с тем же ключом не выполняется."
        )
    if "quota" in text or status == 402:
        return PineconeConnectionError(
            "Лимит Pinecone исчерпан или операция недоступна на текущем тарифе. "
            "Тариф автоматически не меняется."
        )
    if "timeout" in name or status == 408:
        return PineconeConnectionError("Превышено время ожидания ответа Pinecone.")
    if status == 404 or "notfound" in name:
        return IndexConfigurationError("Запрошенный ресурс Pinecone не найден.")
    if status in {400, 422}:
        return IndexConfigurationError(
            "Pinecone отклонил параметры запроса. Конфигурация индекса автоматически не меняется."
        )
    return PineconeConnectionError("Не удалось выполнить операцию Pinecone.")
