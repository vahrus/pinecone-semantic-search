"""Оценка контрольных запросов по фактической выдаче."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from datetime import datetime

from config import AppSettings
from services.exceptions import QueryValidationError, SearchError
from services.schemas import (
    ALLOWED_CATEGORIES,
    CONTROL_QUERY_COUNT,
    CONTROL_TOP_K,
    ControlQuery,
    ControlReport,
    EvaluationSummary,
    QueryEvaluation,
    SearchHit,
)
from services.search_service import SearchService

logger = logging.getLogger(__name__)


class EvaluationService:
    """Считает Hit@k и MRR, не изменяя поисковую выдачу."""

    def __init__(self, settings: AppSettings, search_service: SearchService) -> None:
        self.settings = settings
        self.search = search_service

    def load_queries(self, dataset_ids: Iterable[str], dataset_texts: Iterable[str]) -> list[ControlQuery]:
        """Прочитать пять контрольных запросов."""

        path = self.settings.queries_path
        if not path.is_file():
            raise QueryValidationError("Файл контрольных запросов не найден: data/test_queries.json.")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise QueryValidationError(f"Некорректный JSON контрольных запросов: {exc}") from exc
        if not isinstance(payload, list):
            raise QueryValidationError("Корень data/test_queries.json должен быть массивом.")
        known_ids = set(dataset_ids)
        known_texts = {text.casefold() for text in dataset_texts}
        queries: list[ControlQuery] = []
        seen: set[str] = set()
        for position, item in enumerate(payload, start=1):
            queries.append(self._parse_query(item, position, known_ids, known_texts))
            if queries[-1].id in seen:
                raise QueryValidationError(f"Дублируется ID контрольного запроса {queries[-1].id}.")
            seen.add(queries[-1].id)
        if len(queries) != CONTROL_QUERY_COUNT:
            raise QueryValidationError(
                f"Ожидается {CONTROL_QUERY_COUNT} контрольных запросов, получено {len(queries)}."
            )
        return queries

    def preflight(self) -> int:
        """Проверить наличие данных до платного прогона."""

        count = self.search.namespace_count()
        if count <= 0:
            raise SearchError(
                f"В namespace {self.settings.pinecone_namespace} нет записей. "
                "Контрольные запросы не запускались, embedding не создавался."
            )
        return count

    def run(
        self,
        queries: list[ControlQuery],
        *,
        paid_confirmed: bool,
        confirmed_records: int,
        executed_at: datetime,
    ) -> ControlReport:
        """Выполнить запросы без фильтра по ожидаемой категории."""

        evaluations = [
            self._evaluate_one(query, paid_confirmed=paid_confirmed) for query in queries
        ]
        summary = summarize(evaluations)
        return ControlReport(
            observed=True,
            executed_at=executed_at,
            provider=self.settings.embedding_provider,
            model=self.settings.embedding_model,
            dimension=self.settings.embedding_dimension,
            index_name=self.settings.pinecone_index_name,
            namespace=self.settings.pinecone_namespace,
            metric=self.settings.pinecone_metric,
            confirmed_records=confirmed_records,
            evaluations=evaluations,
            summary=summary,
            conclusions=build_conclusions(summary),
        )

    def _evaluate_one(self, query: ControlQuery, *, paid_confirmed: bool) -> QueryEvaluation:
        try:
            result = self.search.search(
                query.query,
                top_k=CONTROL_TOP_K,
                category=None,
                paid_confirmed=paid_confirmed,
            )
        except Exception as exc:
            logger.exception("Контрольный запрос %s завершился ошибкой", query.id)
            return QueryEvaluation(
                query_id=query.id,
                query=query.query,
                expected_category=query.expected_category,
                expected_ids=query.expected_ids,
                hits=(),
                top1_category_match=False,
                hit_at_1=False,
                hit_at_3=False,
                reciprocal_rank=0.0,
                returned_count=0,
                elapsed_seconds=0.0,
                error=str(exc),
            )
        return score_query(
            query,
            result.hits,
            elapsed_seconds=result.elapsed_seconds,
            error=None,
        )

    def _parse_query(
        self,
        item: object,
        position: int,
        known_ids: set[str],
        known_texts: set[str],
    ) -> ControlQuery:
        if not isinstance(item, dict):
            raise QueryValidationError(f"Контрольный запрос {position} должен быть объектом.")
        for name in ("id", "query", "expected_category", "expected_ids"):
            if name not in item:
                raise QueryValidationError(f"В контрольном запросе {position} нет поля {name}.")
        query_id = item["id"]
        text = item["query"]
        category = item["expected_category"]
        expected = item["expected_ids"]
        if not isinstance(query_id, str) or not query_id.strip():
            raise QueryValidationError(f"У контрольного запроса {position} пустой ID.")
        if not isinstance(text, str) or not text.strip():
            raise QueryValidationError(f"Текст контрольного запроса {query_id} пуст.")
        if text.strip().casefold() in known_texts:
            raise QueryValidationError(
                f"Запрос {query_id} совпадает с фразой базы. Формулировка должна отличаться."
            )
        if category not in ALLOWED_CATEGORIES:
            raise QueryValidationError(f"Недопустимая ожидаемая категория у {query_id}.")
        if not isinstance(expected, list) or not expected:
            raise QueryValidationError(f"У запроса {query_id} нет ожидаемых ID.")
        cleaned_ids: list[str] = []
        for value in expected:
            if not isinstance(value, str) or not value.strip():
                raise QueryValidationError(f"У запроса {query_id} пустой ожидаемый ID.")
            cleaned = value.strip()
            if cleaned not in known_ids:
                raise QueryValidationError(
                    f"Ожидаемый ID {cleaned} отсутствует в учебной базе."
                )
            cleaned_ids.append(cleaned)
        if len(set(cleaned_ids)) != len(cleaned_ids):
            raise QueryValidationError(f"У запроса {query_id} повторяются ожидаемые ID.")
        return ControlQuery(
            id=query_id.strip(),
            query=text.strip(),
            expected_category=str(category),
            expected_ids=tuple(cleaned_ids),
        )


def score_query(
    query: ControlQuery,
    hits: list[SearchHit],
    *,
    elapsed_seconds: float,
    error: str | None,
) -> QueryEvaluation:
    """Посчитать метрики одного запроса. Пустая выдача остаётся неуспехом качества."""

    ordered = tuple(sorted(hits, key=lambda hit: (-hit.score, hit.rank, hit.id)))
    returned = tuple(
        SearchHit(
            rank=position,
            id=hit.id,
            score=hit.score,
            category=hit.category,
            text=hit.text,
            source=hit.source,
        )
        for position, hit in enumerate(ordered, start=1)
    )
    expected = set(query.expected_ids)
    top1_category = bool(returned) and returned[0].category == query.expected_category
    hit_at_1 = bool(returned) and returned[0].id in expected
    hit_at_3 = any(hit.id in expected for hit in returned[:3])
    reciprocal = 0.0
    for hit in returned:
        if hit.id in expected:
            reciprocal = 1.0 / hit.rank
            break
    return QueryEvaluation(
        query_id=query.id,
        query=query.query,
        expected_category=query.expected_category,
        expected_ids=query.expected_ids,
        hits=returned,
        top1_category_match=top1_category and error is None,
        hit_at_1=hit_at_1 and error is None,
        hit_at_3=hit_at_3 and error is None,
        reciprocal_rank=reciprocal if error is None else 0.0,
        returned_count=len(returned),
        elapsed_seconds=elapsed_seconds,
        error=error,
    )


def summarize(evaluations: list[QueryEvaluation]) -> EvaluationSummary:
    """Агрегировать серию. Технические ошибки остаются в знаменателе качества."""

    total = len(evaluations)
    failed = sum(1 for item in evaluations if item.error)
    successful = total - failed
    category_matches = sum(1 for item in evaluations if item.top1_category_match)
    hit1 = sum(1 for item in evaluations if item.hit_at_1)
    hit3 = sum(1 for item in evaluations if item.hit_at_3)
    reciprocal_sum = sum(item.reciprocal_rank for item in evaluations)
    timing = [item.elapsed_seconds for item in evaluations if item.error is None]
    quality_denominator = total
    return EvaluationSummary(
        total_queries=total,
        successful_queries=successful,
        failed_queries=failed,
        top1_category_matches=category_matches,
        hit_at_1_count=hit1,
        hit_at_3_count=hit3,
        top1_category_accuracy=_ratio(category_matches, quality_denominator),
        hit_rate_at_1=_ratio(hit1, quality_denominator),
        hit_rate_at_3=_ratio(hit3, quality_denominator),
        mrr=_ratio(reciprocal_sum, quality_denominator),
        average_elapsed_seconds=(sum(timing) / len(timing)) if timing else None,
        quality_denominator=quality_denominator,
        timing_denominator=len(timing),
    )


def build_conclusions(summary: EvaluationSummary) -> list[str]:
    """Сформулировать выводы по фактическим метрикам."""

    lines = [
        (
            f"Технически выполнено {summary.successful_queries} из {summary.total_queries} "
            "контрольных запросов."
        )
    ]
    if summary.failed_queries:
        lines.append(
            f"Технических ошибок: {summary.failed_queries}. Они входят в знаменатель "
            f"метрик качества ({summary.quality_denominator})."
        )
    lines.append(
        "Top-1 Category Accuracy = "
        f"{summary.top1_category_matches}/{summary.quality_denominator} = "
        f"{summary.top1_category_accuracy:.3f}. "
        + (
            "Ориентир 0.800 достигнут."
            if summary.top1_category_accuracy >= 0.8
            else "Ориентир 0.800 не достигнут."
        )
    )
    lines.append(
        "Hit Rate@3 = "
        f"{summary.hit_at_3_count}/{summary.quality_denominator} = "
        f"{summary.hit_rate_at_3:.3f}. "
        + (
            "Ориентир 0.800 достигнут."
            if summary.hit_rate_at_3 >= 0.8
            else "Ориентир 0.800 не достигнут."
        )
    )
    lines.append(
        "Hit Rate@1 = "
        f"{summary.hit_at_1_count}/{summary.quality_denominator} = "
        f"{summary.hit_rate_at_1:.3f}. MRR = "
        f"{summary.mrr:.3f} при знаменателе {summary.quality_denominator}."
    )
    if summary.average_elapsed_seconds is None:
        lines.append("Среднее время успешного запроса не вычислялось: успешных запросов нет.")
    else:
        lines.append(
            "Среднее время успешного запроса: "
            f"{summary.average_elapsed_seconds:.3f} с при знаменателе {summary.timing_denominator}."
        )
    lines.append(
        "Пять контрольных запросов не являются оценкой качества промышленной RAG-системы."
    )
    lines.append(
        "Cosine score показывает сходство векторов и не переводится в вероятность или процент точности."
    )
    return lines


def _ratio(numerator: float, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator
