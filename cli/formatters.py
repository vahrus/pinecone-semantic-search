"""Таблицы и панели консольного интерфейса."""

from __future__ import annotations

from collections.abc import Sequence

from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config import AppSettings
from services.schemas import (
    ControlReport,
    EmbeddingTestResult,
    IndexStats,
    SearchHit,
    SearchResult,
    StoredRecord,
    UploadPlan,
    UploadResult,
)


def render_header() -> Panel:
    """Заголовок приложения для главного экрана."""

    body = Text.from_markup(
        "[bold]Pinecone Vector Database | AI Automation Knowledge Base | VPg02[/bold]",
        justify="center",
    )
    return Panel(body, title="AVAHRUS SEMANTIC SEARCH", border_style="cyan")


def render_menu() -> Table:
    """Главное меню."""

    table = Table(title="Меню", show_header=False, expand=True, border_style="cyan")
    table.add_column("Пункт", style="bold cyan", width=4)
    table.add_column("Действие")
    rows = (
        ("1", "Проверить подключение к API"),
        ("2", "Создать индекс Pinecone"),
        ("3", "Протестировать embedding-модель"),
        ("4", "Загрузить базу знаний"),
        ("5", "Посмотреть статистику индекса"),
        ("6", "Найти запись по ID"),
        ("7", "Выполнить семантический поиск"),
        ("8", "Запустить 5 контрольных запросов"),
        ("9", "Экспортировать результаты"),
        ("0", "Выход"),
    )
    for number, title in rows:
        table.add_row(number, title)
    return table


def render_settings(settings: AppSettings) -> Table:
    """Показать конфигурацию без секретов."""

    view = settings.public_view()
    table = Table(title="Конфигурация", expand=True)
    table.add_column("Параметр", style="cyan")
    table.add_column("Значение", overflow="fold")
    for key, value in view.items():
        table.add_row(escape(str(key)), escape(str(value)))
    return table


def render_hits(hits: Sequence[SearchHit]) -> Table:
    """Таблица результатов поиска."""

    table = Table(title="Результаты поиска", expand=True)
    table.add_column("№", justify="right", width=3)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Score", justify="right")
    table.add_column("Категория")
    table.add_column("Текст", overflow="fold")
    for hit in hits:
        table.add_row(
            str(hit.rank),
            escape(hit.id),
            f"{hit.score:.6f}",
            escape(hit.category),
            escape(hit.text),
        )
    return table


def render_search(result: SearchResult) -> Panel:
    """Подпись к выдаче: запрос, фильтр и время."""

    category = result.category or "все категории"
    text = (
        f"Запрос: {result.query}\n"
        f"top_k: {result.top_k}\n"
        f"Фильтр категории: {category}\n"
        f"Время: {result.elapsed_seconds:.3f} с\n"
        "Score — cosine similarity, а не вероятность правильного ответа."
    )
    return Panel(escape(text), title="Параметры поиска", border_style="cyan")


def render_record(record: StoredRecord) -> Table:
    """Карточка записи, найденной по ID."""

    table = Table(title=f"Запись {escape(record.id)}", expand=True)
    table.add_column("Поле", style="cyan")
    table.add_column("Значение", overflow="fold")
    rows = (
        ("ID", record.id),
        ("Категория", record.category),
        ("Источник", record.source),
        ("Модель", record.embedding_model),
        ("Провайдер", record.embedding_provider),
        ("Размерность", str(record.embedding_dimension or "не указана")),
        ("Текст", record.text),
    )
    for name, value in rows:
        table.add_row(name, escape(value))
    return table


def render_embedding_test(result: EmbeddingTestResult) -> Table:
    """Краткий отчёт о демонстрационном векторе."""

    table = Table(title="Проверка embedding-модели", expand=True)
    table.add_column("Поле", style="cyan")
    table.add_column("Значение", overflow="fold")
    preview = ", ".join(f"{value:.6f}" for value in result.preview)
    status = "вектор прошёл проверку" if result.valid else "проверка не пройдена"
    rows = (
        ("Исходная фраза", result.text),
        ("Провайдер", result.provider),
        ("Модель", result.model),
        ("Фактическая размерность", str(result.dimension)),
        ("Первые 10 элементов", preview),
        ("Время выполнения", f"{result.elapsed_seconds:.3f} с"),
        ("Статус проверки", status),
    )
    for name, value in rows:
        table.add_row(name, escape(value))
    return table


def render_upload_plan(plan: UploadPlan) -> Table:
    """Сводка плана загрузки до платных запросов."""

    table = Table(title="План загрузки базы знаний", expand=True)
    table.add_column("Показатель", style="cyan")
    table.add_column("Значение", overflow="fold")
    categories = ", ".join(f"{name}: {count}" for name, count in plan.categories.items())
    rows = (
        ("Фраз", str(plan.total)),
        ("Категории", categories),
        ("Провайдер", plan.provider),
        ("Модель", plan.model),
        ("Уже совпадают и не встраиваются повторно", str(len(plan.unchanged_ids))),
        ("Требуют embedding", str(len(plan.pending))),
        ("Записей в namespace сейчас", str(plan.namespace_count)),
        ("Чужих ID", str(len(plan.foreign_ids))),
    )
    for name, value in rows:
        table.add_row(name, escape(value))
    return table


def render_upload_result(result: UploadResult) -> Table:
    """Итог загрузки, включая частичный успех."""

    table = Table(title="Итог загрузки", expand=True)
    table.add_column("Показатель", style="cyan")
    table.add_column("Значение", overflow="fold")
    rows = (
        ("Всего фраз", str(result.total)),
        ("Отправлено в Embedding API", str(result.embedded)),
        ("Пропущено без изменений", str(result.skipped)),
        ("Принято upsert", str(result.upserted)),
        ("Подтверждено в namespace", str(result.confirmed)),
        ("Записей namespace по статистике", str(result.namespace_count)),
        ("Не подтверждены", ", ".join(result.failed_ids) or "нет"),
        ("Полное подтверждение", "да" if result.fully_confirmed else "нет"),
    )
    for name, value in rows:
        table.add_row(name, escape(value))
    return table


def render_stats(stats: IndexStats) -> Table:
    """Статистика индекса."""

    table = Table(title="Статистика индекса", expand=True)
    table.add_column("Показатель", style="cyan")
    table.add_column("Значение")
    rows = (
        ("Индекс", stats.index_name),
        ("Размерность", str(stats.dimension if stats.dimension is not None else "не получена")),
        ("Метрика", stats.metric),
        ("Всего векторов", str(stats.total_vector_count)),
        ("Namespace", stats.namespace),
        ("Векторов в namespace", str(stats.namespace_vector_count)),
    )
    for name, value in rows:
        table.add_row(name, escape(value))
    return table


def render_control_summary(report: ControlReport) -> Table:
    """Краткие метрики контрольного прогона."""

    summary = report.summary
    table = Table(title="Контрольные запросы", expand=True)
    table.add_column("Метрика", style="cyan")
    table.add_column("Значение", overflow="fold")
    average = (
        "не вычислялось"
        if summary.average_elapsed_seconds is None
        else f"{summary.average_elapsed_seconds:.3f} с / {summary.timing_denominator}"
    )
    rows = (
        ("Успешно", f"{summary.successful_queries} из {summary.total_queries}"),
        ("Технические ошибки", str(summary.failed_queries)),
        (
            "Top-1 Category Accuracy",
            f"{summary.top1_category_matches}/{summary.quality_denominator} = "
            f"{summary.top1_category_accuracy:.3f}",
        ),
        (
            "Hit Rate@1",
            f"{summary.hit_at_1_count}/{summary.quality_denominator} = {summary.hit_rate_at_1:.3f}",
        ),
        (
            "Hit Rate@3",
            f"{summary.hit_at_3_count}/{summary.quality_denominator} = {summary.hit_rate_at_3:.3f}",
        ),
        ("MRR", f"{summary.mrr:.3f}; знаменатель {summary.quality_denominator}"),
        ("Среднее время успешных запросов", average),
        ("Записей в namespace", str(report.confirmed_records)),
    )
    for name, value in rows:
        table.add_row(name, escape(value))
    return table
