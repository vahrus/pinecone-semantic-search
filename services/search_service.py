"""Семантический поиск по namespace учебной базы."""

from __future__ import annotations

import time
from collections.abc import Callable

from config import AppSettings
from services.embedding_client import EmbeddingClient
from services.exceptions import SearchError
from services.pinecone_client import PineconeClient
from services.schemas import ALLOWED_CATEGORIES, MAX_QUERY_CHARS, SearchHit, SearchResult, StoredRecord


class SearchService:
    """Преобразует запрос в вектор и возвращает ранжированные тексты."""

    def __init__(
        self,
        settings: AppSettings,
        embedding_client: EmbeddingClient,
        pinecone_client: PineconeClient,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.settings = settings
        self.embeddings = embedding_client
        self.pinecone = pinecone_client
        self._clock = clock

    def namespace_count(self) -> int:
        """Сколько записей видно в рабочем namespace."""

        self.settings.require_pinecone()
        self.pinecone.connect_to_index()
        return self.pinecone.get_index_stats().namespace_vector_count

    def search(
        self,
        query: str,
        top_k: int | None = None,
        category: str | None = None,
        *,
        paid_confirmed: bool,
    ) -> SearchResult:
        """Выполнить семантический поиск без подмены результатов."""

        cleaned = self._validate_query(query)
        limit = self._validate_top_k(self.settings.search_top_k if top_k is None else top_k)
        selected = self._validate_category(category)
        if self.namespace_count() <= 0:
            raise SearchError(
                f"В namespace {self.settings.pinecone_namespace} нет записей. "
                "Сначала загрузите базу знаний. Embedding запроса не создавался."
            )
        started = self._clock()
        vector = self.embeddings.get_embedding(cleaned, paid_confirmed=paid_confirmed)
        self.embeddings.validate_embedding(vector)
        rows = self.pinecone.search_vectors(vector, limit, selected)
        hits = [
            SearchHit(
                rank=position,
                id=str(row["id"]),
                score=float(row["score"]),
                category=str(row["category"]),
                text=str(row["text"]),
                source=str(row.get("source", "")),
            )
            for position, row in enumerate(rows, start=1)
        ]
        hits.sort(key=lambda hit: (-hit.score, hit.rank, hit.id))
        hits = [
            SearchHit(
                rank=position,
                id=hit.id,
                score=hit.score,
                category=hit.category,
                text=hit.text,
                source=hit.source,
            )
            for position, hit in enumerate(hits, start=1)
        ]
        elapsed = max(0.0, self._clock() - started)
        return SearchResult(
            query=cleaned,
            top_k=limit,
            category=selected,
            hits=hits,
            elapsed_seconds=elapsed,
        )

    def get_by_id(self, record_id: str) -> StoredRecord | None:
        """Вернуть исходный текст записи по стабильному ID."""

        cleaned = record_id.strip()
        if not cleaned:
            raise SearchError("ID записи не может быть пустым.")
        self.settings.require_pinecone()
        self.pinecone.connect_to_index()
        return self.pinecone.fetch_vector(cleaned)

    def validate_request(
        self,
        query: str,
        top_k: int | None = None,
        category: str | None = None,
    ) -> None:
        """Проверить запрос и наличие данных до платного embedding."""

        self._validate_query(query)
        self._validate_top_k(self.settings.search_top_k if top_k is None else top_k)
        self._validate_category(category)
        if self.namespace_count() <= 0:
            raise SearchError(
                f"В namespace {self.settings.pinecone_namespace} нет записей. "
                "Сначала загрузите базу знаний. Embedding запроса не создавался."
            )

    def _validate_query(self, query: str) -> str:
        if not isinstance(query, str) or not query.strip():
            raise SearchError("Поисковый запрос не может быть пустым.")
        cleaned = query.strip()
        if len(cleaned) > MAX_QUERY_CHARS:
            raise SearchError(
                f"Запрос длиннее {MAX_QUERY_CHARS} символов. Сократите его до обращения к API."
            )
        return cleaned

    def _validate_top_k(self, top_k: int) -> int:
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise SearchError("top_k должен быть целым числом.")
        if top_k < 1 or top_k > self.settings.search_max_top_k:
            raise SearchError(
                f"top_k должен быть от 1 до {self.settings.search_max_top_k}."
            )
        return top_k

    def _validate_category(self, category: str | None) -> str | None:
        if category is None or not str(category).strip():
            return None
        cleaned = str(category).strip()
        if cleaned not in ALLOWED_CATEGORIES:
            raise SearchError(
                "Категория фильтра должна быть одной из: " + ", ".join(ALLOWED_CATEGORIES) + "."
            )
        return cleaned
