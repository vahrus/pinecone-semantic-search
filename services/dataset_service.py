"""Загрузка, проверка и отправка учебной базы знаний."""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence

from config import AppSettings
from services.embedding_client import EmbeddingClient
from services.exceptions import DatasetValidationError, NamespaceConflictError, PartialUploadError
from services.pinecone_client import PineconeClient
from services.schemas import (
    ALLOWED_CATEGORIES,
    DATASET_SOURCE,
    EXPECTED_CATEGORY_SIZE,
    EXPECTED_RECORD_COUNT,
    PROJECT_MARKER,
    KnowledgeRecord,
    StoredRecord,
    UploadPlan,
    UploadResult,
    VectorRecord,
)

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]


class DatasetService:
    """Проверяет JSON и загружает векторы в namespace проекта."""

    def __init__(
        self,
        settings: AppSettings,
        embedding_client: EmbeddingClient,
        pinecone_client: PineconeClient,
    ) -> None:
        self.settings = settings
        self.embeddings = embedding_client
        self.pinecone = pinecone_client

    def load_dataset(self) -> list[KnowledgeRecord]:
        """Прочитать и проверить файл учебной базы."""

        path = self.settings.dataset_path
        if not path.is_file():
            raise DatasetValidationError(
                "Файл набора данных не найден: data/knowledge_base.json."
            )
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Некорректный JSON набора данных: {exc}") from exc
        if not isinstance(payload, list):
            raise DatasetValidationError("Корень data/knowledge_base.json должен быть массивом.")
        records = [self._parse_record(item, index) for index, item in enumerate(payload, start=1)]
        self.validate_dataset(records)
        return records

    def validate_dataset(self, records: Sequence[KnowledgeRecord]) -> None:
        """Проверить уникальность, категории и объём учебного набора."""

        if len(records) < EXPECTED_RECORD_COUNT:
            raise DatasetValidationError(
                f"В наборе {len(records)} фраз, требуется ровно {EXPECTED_RECORD_COUNT}."
            )
        if len(records) != EXPECTED_RECORD_COUNT:
            raise DatasetValidationError(
                f"Учебный набор должен содержать ровно {EXPECTED_RECORD_COUNT} фраз, "
                f"получено {len(records)}."
            )
        seen_ids: set[str] = set()
        seen_texts: set[str] = set()
        counts: Counter[str] = Counter()
        for record in records:
            if record.id in seen_ids:
                raise DatasetValidationError(f"Дублируется ID {record.id}.")
            seen_ids.add(record.id)
            normalized = record.text.casefold()
            if normalized in seen_texts:
                raise DatasetValidationError("В наборе есть повторяющийся текст.")
            seen_texts.add(normalized)
            if record.category not in ALLOWED_CATEGORIES:
                raise DatasetValidationError(
                    f"Недопустимая категория {record.category} у записи {record.id}."
                )
            if record.source != DATASET_SOURCE:
                raise DatasetValidationError(
                    f"Источник записи {record.id} должен быть {DATASET_SOURCE}."
                )
            counts[record.category] += 1
        for category in ALLOWED_CATEGORIES:
            size = counts[category]
            if size != EXPECTED_CATEGORY_SIZE:
                raise DatasetValidationError(
                    f"В категории {category} записей: {size}. Ожидается {EXPECTED_CATEGORY_SIZE}."
                )

    def get_dataset_stats(self, records: Sequence[KnowledgeRecord] | None = None) -> dict[str, object]:
        """Посчитать число фраз и распределение по категориям."""

        items = list(records) if records is not None else self.load_dataset()
        counts = Counter(record.category for record in items)
        return {
            "count": len(items),
            "categories": {category: counts[category] for category in ALLOWED_CATEGORIES},
        }

    def prepare_vectors(
        self,
        records: Sequence[KnowledgeRecord],
        embeddings: Sequence[Sequence[float]],
    ) -> list[VectorRecord]:
        """Собрать документы Pinecone и повторно проверить векторы."""

        if len(records) != len(embeddings):
            raise DatasetValidationError(
                "Число embeddings не совпадает с числом фраз. Запись в индекс остановлена."
            )
        prepared: list[VectorRecord] = []
        for record, raw_vector in zip(records, embeddings, strict=True):
            vector = self.embeddings.validate_embedding(raw_vector)
            prepared.append(
                VectorRecord(
                    id=record.id,
                    values=vector,
                    text=record.text,
                    category=record.category,
                    source=record.source,
                    embedding_model=self.settings.embedding_model,
                    embedding_provider=self.settings.embedding_provider,
                    embedding_dimension=self.settings.embedding_dimension,
                )
            )
        return prepared

    def plan_upload(self) -> UploadPlan:
        """Сверить набор с namespace до создания embeddings."""

        self.settings.require_embedding()
        self.settings.require_pinecone()
        records = self.load_dataset()
        self.pinecone.connect_to_index()
        inspection = self.pinecone.inspect_namespace()
        if not inspection.readable:
            raise NamespaceConflictError(
                "Не удалось безопасно прочитать содержимое namespace "
                f"{self.settings.pinecone_namespace}. Загрузка остановлена, "
                "существующие записи не перезаписываются."
            )
        stored = self.pinecone.fetch_records([record.id for record in records])
        pending: list[KnowledgeRecord] = []
        unchanged: list[str] = []
        for record in records:
            current = stored.get(record.id)
            if current is not None and _same_content(record, current, self.settings):
                unchanged.append(record.id)
            else:
                pending.append(record)
        stats = self.get_dataset_stats(records)
        categories = stats["categories"]
        assert isinstance(categories, dict)
        logger.info(
            "План загрузки: всего %s, без изменений %s, к встраиванию %s",
            len(records),
            len(unchanged),
            len(pending),
        )
        return UploadPlan(
            total=len(records),
            categories={str(key): int(value) for key, value in categories.items()},
            pending=pending,
            unchanged_ids=unchanged,
            foreign_ids=list(inspection.foreign_ids),
            namespace_count=inspection.vector_count,
            provider=self.settings.embedding_provider,
            model=self.settings.embedding_model,
        )

    def upload_dataset(
        self,
        plan: UploadPlan,
        *,
        paid_confirmed: bool,
        foreign_confirmed: bool,
        on_progress: ProgressCallback | None = None,
    ) -> UploadResult:
        """Создать недостающие embeddings и дождаться их появления в индексе."""

        if plan.foreign_ids and not foreign_confirmed:
            preview = ", ".join(plan.foreign_ids[:20])
            raise NamespaceConflictError(
                "Namespace содержит записи другого проекта "
                f"({len(plan.foreign_ids)}): {preview}. Они не удаляются и не "
                "перезаписываются без явного подтверждения."
            )
        vectors: list[VectorRecord] = []
        if plan.pending:
            embeddings = self._embed_pending(plan.pending, paid_confirmed, on_progress)
            vectors = self.prepare_vectors(plan.pending, embeddings)
            if on_progress is not None:
                on_progress(0, 1, "upsert")
            upserted = self.pinecone.upsert_vectors(vectors)
            if on_progress is not None:
                on_progress(1, 1, "upsert")
            failed = list(upserted.failed_ids)
            accepted = upserted.accepted
        else:
            upserted_failed: list[str] = []
            failed = upserted_failed
            accepted = 0
        if on_progress is not None:
            on_progress(0, 1, "sync")
        expected_ids = [record.id for record in plan.pending] + list(plan.unchanged_ids)
        confirmed_ids = self.pinecone.wait_until_synced(expected_ids)
        if on_progress is not None:
            on_progress(1, 1, "sync")
        confirmed = set(confirmed_ids)
        missing = [record_id for record_id in expected_ids if record_id not in confirmed]
        failed_ids = list(dict.fromkeys([*failed, *missing]))
        stats = self.pinecone.get_index_stats()
        result = UploadResult(
            total=plan.total,
            embedded=len(plan.pending),
            skipped=len(plan.unchanged_ids),
            upserted=accepted,
            confirmed=len(confirmed_ids),
            failed_ids=failed_ids,
            namespace_count=stats.namespace_vector_count,
            fully_confirmed=not failed_ids,
        )
        if failed_ids:
            raise PartialUploadError(
                "Загрузка выполнена частично. "
                f"Обработано фраз: {result.embedded}. "
                f"Подтверждено в Pinecone вместе с неизменёнными: {result.confirmed}. "
                f"Не удалось обработать ID: {', '.join(failed_ids)}. "
                "Повторите пункт меню «Загрузить базу знаний»: неизменённые записи "
                "не отправляются в Embedding API повторно.",
                processed=result.embedded,
                confirmed=result.confirmed,
                failed_ids=failed_ids,
            )
        return result

    def _embed_pending(
        self,
        records: Sequence[KnowledgeRecord],
        paid_confirmed: bool,
        on_progress: ProgressCallback | None,
    ) -> list[list[float]]:
        batch_size = self.settings.embedding_batch_size
        batches = [records[offset : offset + batch_size] for offset in range(0, len(records), batch_size)]
        vectors: list[list[float]] = []
        for index, batch in enumerate(batches, start=1):
            if on_progress is not None:
                on_progress(index - 1, len(batches), "embed")
            vectors.extend(
                self.embeddings.get_embeddings(
                    [record.text for record in batch],
                    paid_confirmed=paid_confirmed,
                )
            )
            if on_progress is not None:
                on_progress(index, len(batches), "embed")
        return vectors

    def _parse_record(self, item: object, position: int) -> KnowledgeRecord:
        if not isinstance(item, dict):
            raise DatasetValidationError(f"Запись {position} должна быть объектом JSON.")
        missing = [name for name in ("id", "text", "category", "source") if name not in item]
        if missing:
            raise DatasetValidationError(
                f"В записи {position} нет обязательных полей: {', '.join(missing)}."
            )
        record_id = item["id"]
        text = item["text"]
        category = item["category"]
        source = item["source"]
        if not isinstance(record_id, str) or not record_id.strip():
            raise DatasetValidationError(f"У записи {position} пустой ID.")
        if not isinstance(text, str) or not text.strip():
            raise DatasetValidationError(f"У записи {record_id} пустой текст.")
        if not isinstance(category, str) or not category.strip():
            raise DatasetValidationError(f"У записи {record_id} пустая категория.")
        if not isinstance(source, str) or not source.strip():
            raise DatasetValidationError(f"У записи {record_id} пустой источник.")
        return KnowledgeRecord(
            id=record_id.strip(),
            text=text.strip(),
            category=category.strip(),
            source=source.strip(),
        )


def _same_content(record: KnowledgeRecord, stored: StoredRecord, settings: AppSettings) -> bool:
    return (
        stored.text == record.text
        and stored.category == record.category
        and stored.source == record.source
        and stored.embedding_model == settings.embedding_model
        and stored.embedding_provider == settings.embedding_provider
        and stored.embedding_dimension == settings.embedding_dimension
        and stored.project == PROJECT_MARKER
    )
