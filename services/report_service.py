"""Экспорт фактических результатов контрольного поиска."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from config import AppSettings
from services.exceptions import ReportError
from services.schemas import ControlReport, QueryEvaluation


class ReportService:
    """Сохраняет JSON и Markdown только для наблюдаемого прогона."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    def export(
        self,
        report: ControlReport,
        *,
        moment: datetime | None = None,
    ) -> tuple[Path, Path]:
        """Записать пару файлов ``search_results_YYYYMMDD_HHMMSS``."""

        if not report.observed:
            raise ReportError(
                "Отчёт не создан: нет фактически выполненного контрольного поиска. "
                "Шаблон не подменяет результаты."
            )
        if not report.evaluations:
            raise ReportError("Отчёт не создан: в прогоне нет ни одного контрольного запроса.")
        stamp_source = moment or report.executed_at
        stamp = stamp_source.strftime("%Y%m%d_%H%M%S")
        directory = self.settings.reports_dir
        try:
            directory.mkdir(parents=True, exist_ok=True)
            json_path = directory / f"search_results_{stamp}.json"
            markdown_path = directory / f"search_results_{stamp}.md"
            json_path.write_text(
                json.dumps(self.to_payload(report), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            markdown_path.write_text(self.to_markdown(report), encoding="utf-8")
        except OSError as exc:
            raise ReportError(f"Не удалось сохранить отчёт: {exc.strerror or exc}") from exc
        return json_path, markdown_path

    def to_payload(self, report: ControlReport) -> dict[str, object]:
        """Собрать словарь отчёта без секретов."""

        summary = report.summary
        return {
            "project": "AVAHRUS Semantic Search",
            "observed": True,
            "executed_at": report.executed_at.isoformat(timespec="seconds"),
            "embedding": {
                "provider": report.provider,
                "model": report.model,
                "dimension": report.dimension,
            },
            "pinecone": {
                "index_name": report.index_name,
                "namespace": report.namespace,
                "metric": report.metric,
                "confirmed_records": report.confirmed_records,
            },
            "control_query_count": len(report.evaluations),
            "queries": [self._query_payload(item) for item in report.evaluations],
            "metrics": {
                "successful_queries": summary.successful_queries,
                "failed_queries": summary.failed_queries,
                "top1_category_matches": summary.top1_category_matches,
                "hit_at_1_count": summary.hit_at_1_count,
                "hit_at_3_count": summary.hit_at_3_count,
                "top1_category_accuracy": summary.top1_category_accuracy,
                "hit_rate_at_1": summary.hit_rate_at_1,
                "hit_rate_at_3": summary.hit_rate_at_3,
                "mrr": summary.mrr,
                "average_elapsed_seconds": summary.average_elapsed_seconds,
                "quality_denominator": summary.quality_denominator,
                "timing_denominator": summary.timing_denominator,
            },
            "errors": [
                {"query_id": item.query_id, "message": item.error}
                for item in report.evaluations
                if item.error
            ],
            "conclusions": list(report.conclusions),
        }

    def to_markdown(self, report: ControlReport) -> str:
        """Собрать отчёт в Markdown на русском языке."""

        summary = report.summary
        lines = [
            "# AVAHRUS Semantic Search",
            "",
            "Фактические результаты контрольного семантического поиска.",
            "",
            f"- Дата и время: {report.executed_at.isoformat(timespec='seconds')}",
            f"- Провайдер Embedding API: {report.provider}",
            f"- Модель: {report.model}",
            f"- Фактическая размерность: {report.dimension}",
            f"- Индекс: {report.index_name}",
            f"- Namespace: {report.namespace}",
            f"- Метрика сходства: {report.metric}",
            f"- Подтверждённых записей в namespace: {report.confirmed_records}",
            f"- Контрольных запросов: {len(report.evaluations)}",
            "",
            "## Запросы",
            "",
        ]
        for item in report.evaluations:
            lines.extend(self._query_markdown(item))
        average = (
            "не вычислялось"
            if summary.average_elapsed_seconds is None
            else f"{summary.average_elapsed_seconds:.3f} с"
        )
        lines.extend(
            [
                "## Агрегированные метрики",
                "",
                f"- Успешно выполнено: {summary.successful_queries} из {summary.total_queries}",
                f"- Технические ошибки: {summary.failed_queries}",
                (
                    "- Top-1 Category Accuracy: "
                    f"{summary.top1_category_matches}/{summary.quality_denominator} = "
                    f"{summary.top1_category_accuracy:.3f}"
                ),
                (
                    "- Hit Rate@1: "
                    f"{summary.hit_at_1_count}/{summary.quality_denominator} = "
                    f"{summary.hit_rate_at_1:.3f}"
                ),
                (
                    "- Hit Rate@3: "
                    f"{summary.hit_at_3_count}/{summary.quality_denominator} = "
                    f"{summary.hit_rate_at_3:.3f}"
                ),
                f"- MRR: {summary.mrr:.3f}; знаменатель качества: {summary.quality_denominator}",
                (
                    f"- Среднее время успешного запроса: {average}; "
                    f"знаменатель времени: {summary.timing_denominator}"
                ),
                "",
                "## Технические ошибки",
                "",
            ]
        )
        errors = [item for item in report.evaluations if item.error]
        if not errors:
            lines.append("Технических ошибок нет.")
        else:
            for item in errors:
                lines.append(f"- {item.query_id}: {item.error}")
        lines.extend(["", "## Выводы", ""])
        for conclusion in report.conclusions:
            lines.append(f"- {conclusion}")
        lines.append("")
        return "\n".join(lines)

    def _query_payload(self, item: QueryEvaluation) -> dict[str, object]:
        return {
            "id": item.query_id,
            "query": item.query,
            "expected_category": item.expected_category,
            "expected_ids": list(item.expected_ids),
            "returned_ids": [hit.id for hit in item.hits],
            "results": [
                {
                    "rank": hit.rank,
                    "id": hit.id,
                    "score": hit.score,
                    "category": hit.category,
                    "text": hit.text,
                }
                for hit in item.hits
            ],
            "evaluation": {
                "top1_category_match": item.top1_category_match,
                "hit_at_1": item.hit_at_1,
                "hit_at_3": item.hit_at_3,
                "reciprocal_rank": item.reciprocal_rank,
                "returned_count": item.returned_count,
                "elapsed_seconds": item.elapsed_seconds,
                "error": item.error,
            },
        }

    def _query_markdown(self, item: QueryEvaluation) -> list[str]:
        lines = [
            f"### {item.query_id}",
            "",
            f"Запрос: {item.query}",
            "",
            f"Ожидаемая категория: {item.expected_category}",
            "",
            "Ожидаемые ID: " + ", ".join(item.expected_ids),
            "",
            "Фактически возвращённые ID: "
            + (", ".join(hit.id for hit in item.hits) if item.hits else "нет"),
            "",
            "| № | ID | Score | Категория | Текст |",
            "|---|---|---:|---|---|",
        ]
        if not item.hits:
            lines.append("| — | — | — | — | Совпадений нет |")
        else:
            for hit in item.hits:
                text = hit.text.replace("|", "\\|").replace("\n", " ")
                lines.append(
                    f"| {hit.rank} | {hit.id} | {hit.score:.6f} | {hit.category} | {text} |"
                )
        lines.extend(
            [
                "",
                (
                    f"Top-1 Category Match: {_yes(item.top1_category_match)}; "
                    f"Hit@1: {_yes(item.hit_at_1)}; Hit@3: {_yes(item.hit_at_3)}; "
                    f"Reciprocal Rank: {item.reciprocal_rank:.3f}; "
                    f"время: {item.elapsed_seconds:.3f} с."
                ),
                "",
            ]
        )
        if item.error:
            lines.extend([f"Техническая ошибка: {item.error}", ""])
        return lines


def _yes(value: bool) -> str:
    return "да" if value else "нет"
