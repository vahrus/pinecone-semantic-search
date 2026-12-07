"""Типы данных предметной области."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

PROJECT_MARKER = "avahrus-semantic-search"
DATASET_SOURCE = "avahrus_educational_dataset"
VECTOR_FIELD = "values"
EXPECTED_RECORD_COUNT = 30
EXPECTED_CATEGORY_SIZE = 5
CONTROL_QUERY_COUNT = 5
CONTROL_TOP_K = 3
DEMO_TEXT = (
    "Искусственный интеллект помогает компаниям автоматизировать "
    "рутинные бизнес-процессы"
)
ALLOWED_CATEGORIES = (
    "rag",
    "automation",
    "assistant",
    "integration",
    "document",
    "analytics",
)
METADATA_FIELDS = (
    "text",
    "category",
    "source",
    "embedding_model",
    "embedding_provider",
    "embedding_dimension",
    "project",
)
MAX_QUERY_CHARS = 4000


@dataclass(frozen=True)
class KnowledgeRecord:
    """Одна фраза учебной базы знаний."""

    id: str
    text: str
    category: str
    source: str


@dataclass(frozen=True)
class VectorRecord:
    """Запись, готовая к отправке в Pinecone."""

    id: str
    values: list[float]
    text: str
    category: str
    source: str
    embedding_model: str
    embedding_provider: str
    embedding_dimension: int

    def as_document(self) -> dict[str, object]:
        """Преобразовать запись в документ Pinecone 2026-07.

        Поле ``values`` — dense vector из схемы индекса. Остальные поля
        сохраняются как метаданные документа и соответствуют требуемым
        ``metadata.*`` учебного задания.
        """

        return {
            "_id": self.id,
            VECTOR_FIELD: self.values,
            "text": self.text,
            "category": self.category,
            "source": self.source,
            "embedding_model": self.embedding_model,
            "embedding_provider": self.embedding_provider,
            "embedding_dimension": self.embedding_dimension,
            "project": PROJECT_MARKER,
        }


@dataclass(frozen=True)
class StoredRecord:
    """Метаданные записи, уже находящейся в namespace."""

    id: str
    text: str
    category: str
    source: str
    embedding_model: str
    embedding_provider: str
    embedding_dimension: int | None
    project: str


@dataclass(frozen=True)
class SearchHit:
    """Один результат семантического поиска."""

    rank: int
    id: str
    score: float
    category: str
    text: str
    source: str = ""


@dataclass(frozen=True)
class SearchResult:
    """Ответ одного поискового запроса."""

    query: str
    top_k: int
    category: str | None
    hits: list[SearchHit]
    elapsed_seconds: float


@dataclass(frozen=True)
class ModelInfo:
    """Описание embedding-модели без обращения к сети."""

    provider: str
    model: str
    dimension: int
    cost_status: str
    price_per_million_tokens_usd: float | None
    price_note: str
    source_url: str


@dataclass(frozen=True)
class ConnectionCheck:
    """Результат проверки канала без создания embedding."""

    ok: bool
    provider: str
    model: str
    model_visible: bool
    embedding_request_performed: bool
    detail: str


@dataclass(frozen=True)
class EmbeddingTestResult:
    """Краткий результат демонстрационного вектора."""

    text: str
    provider: str
    model: str
    dimension: int
    preview: list[float]
    elapsed_seconds: float
    valid: bool


@dataclass(frozen=True)
class IndexInfo:
    """Проверенные параметры индекса Pinecone."""

    name: str
    dimension: int
    metric: str
    cloud: str
    region: str
    ready: bool
    created: bool
    warning: str | None = None


@dataclass(frozen=True)
class IndexStats:
    """Счётчики индекса и рабочего namespace."""

    index_name: str
    dimension: int | None
    total_vector_count: int
    namespace: str
    namespace_vector_count: int
    metric: str


@dataclass(frozen=True)
class NamespaceInspection:
    """Состав namespace перед загрузкой."""

    vector_count: int
    ids: list[str]
    foreign_ids: list[str]
    readable: bool


@dataclass(frozen=True)
class UpsertBatchResult:
    """Итог пакетной записи без скрытия частичного успеха."""

    accepted: int
    failed_ids: list[str]
    timed_out: bool


@dataclass(frozen=True)
class UploadPlan:
    """План загрузки, построенный до платных запросов."""

    total: int
    categories: dict[str, int]
    pending: list[KnowledgeRecord]
    unchanged_ids: list[str]
    foreign_ids: list[str]
    namespace_count: int
    provider: str
    model: str


@dataclass(frozen=True)
class UploadResult:
    """Фактический итог загрузки."""

    total: int
    embedded: int
    skipped: int
    upserted: int
    confirmed: int
    failed_ids: list[str]
    namespace_count: int
    fully_confirmed: bool


@dataclass(frozen=True)
class ControlQuery:
    """Контрольный запрос. Ожидаемые ID не влияют на выдачу."""

    id: str
    query: str
    expected_category: str
    expected_ids: tuple[str, ...]


@dataclass(frozen=True)
class QueryEvaluation:
    """Оценка одного фактически выполненного запроса."""

    query_id: str
    query: str
    expected_category: str
    expected_ids: tuple[str, ...]
    hits: tuple[SearchHit, ...]
    top1_category_match: bool
    hit_at_1: bool
    hit_at_3: bool
    reciprocal_rank: float
    returned_count: int
    elapsed_seconds: float
    error: str | None = None


@dataclass(frozen=True)
class EvaluationSummary:
    """Агрегаты серии. Знаменатель качества включает неудачные запросы."""

    total_queries: int
    successful_queries: int
    failed_queries: int
    top1_category_matches: int
    hit_at_1_count: int
    hit_at_3_count: int
    top1_category_accuracy: float
    hit_rate_at_1: float
    hit_rate_at_3: float
    mrr: float
    average_elapsed_seconds: float | None
    quality_denominator: int
    timing_denominator: int


@dataclass(frozen=True)
class ControlReport:
    """Отчёт, построенный только из наблюдаемых результатов."""

    observed: bool
    executed_at: datetime
    provider: str
    model: str
    dimension: int
    index_name: str
    namespace: str
    metric: str
    confirmed_records: int
    evaluations: list[QueryEvaluation]
    summary: EvaluationSummary
    conclusions: list[str] = field(default_factory=list)
