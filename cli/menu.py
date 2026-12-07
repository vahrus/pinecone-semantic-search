"""Главное меню приложения."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime

from rich.console import Console
from rich.markup import escape

from cli.formatters import (
    render_control_summary,
    render_embedding_test,
    render_header,
    render_hits,
    render_menu,
    render_record,
    render_search,
    render_settings,
    render_stats,
    render_upload_plan,
    render_upload_result,
)
from config import AppSettings
from services.dataset_service import DatasetService
from services.embedding_client import EmbeddingClient
from services.evaluation_service import EvaluationService
from services.exceptions import AppError, PartialUploadError
from services.pinecone_client import PineconeClient
from services.report_service import ReportService
from services.schemas import CONTROL_TOP_K, ControlReport
from services.search_service import SearchService

logger = logging.getLogger(__name__)

InputFunc = Callable[[str], str]


class Application:
    """Консольный сценарий домашнего задания. Секреты в вывод не попадают."""

    def __init__(
        self,
        settings: AppSettings | None,
        *,
        config_error: str | None = None,
        console: Console | None = None,
        input_func: InputFunc | None = None,
        embedding_client: EmbeddingClient | None = None,
        pinecone_client: PineconeClient | None = None,
        dataset_service: DatasetService | None = None,
        search_service: SearchService | None = None,
        evaluation_service: EvaluationService | None = None,
        report_service: ReportService | None = None,
    ) -> None:
        self.settings = settings
        self.config_error = config_error
        self.console = console or Console()
        self._input = input_func or self._console_input
        self.embeddings = embedding_client
        self.pinecone = pinecone_client
        self.dataset = dataset_service
        self.search = search_service
        self.evaluation = evaluation_service
        self.reports = report_service
        self.last_report: ControlReport | None = None
        if settings is not None:
            self.embeddings = embedding_client or EmbeddingClient(settings)
            self.pinecone = pinecone_client or PineconeClient(settings)
            self.dataset = dataset_service or DatasetService(
                settings, self.embeddings, self.pinecone
            )
            self.search = search_service or SearchService(
                settings, self.embeddings, self.pinecone
            )
            self.evaluation = evaluation_service or EvaluationService(settings, self.search)
            self.reports = report_service or ReportService(settings)

    def run(self) -> None:
        """Показывать меню, пока пользователь не завершит работу."""

        self.console.print(render_header())
        if self.config_error:
            self._error(self.config_error)
        elif self.settings is not None and not self.settings.env_file_present:
            self.console.print(
                "[yellow]Файл .env не найден. Справочное меню доступно, "
                "сетевые операции будут остановлены с пояснением.[/yellow]"
            )
        while True:
            try:
                self.console.print(render_menu())
                choice = self._ask("Выберите пункт").strip()
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[cyan]Выход.[/cyan]")
                return
            if choice == "0":
                self.console.print("[cyan]Выход.[/cyan]")
                return
            handler = {
                "1": self.check_connections,
                "2": self.create_index,
                "3": self.test_embedding,
                "4": self.upload_dataset,
                "5": self.show_stats,
                "6": self.find_by_id,
                "7": self.search_query,
                "8": self.run_controls,
                "9": self.export_results,
            }.get(choice)
            if handler is None:
                self.console.print("[yellow]Неизвестный пункт меню. Введите номер от 0 до 9.[/yellow]")
                continue
            try:
                handler()
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[yellow]Операция прервана. Возврат в меню.[/yellow]")
            except AppError as exc:
                self._error(str(exc))
            except Exception:
                logger.exception("Необработанная ошибка интерфейса")
                self._error("Внутренняя ошибка. Подробности записаны в журнал без секретов.")

    def check_connections(self) -> None:
        """Проверить Embedding API и Pinecone без создания векторов и индекса."""

        settings = self._require_settings()
        self.console.print(render_settings(settings))
        embedding = self._embedding_client().check_connection()
        names = self._pinecone_client().check_connection()
        self._ok(embedding.detail)
        self.console.print(
            "Индексы проекта: " + (", ".join(names) if names else "список пуст")
        )
        if not embedding.embedding_request_performed:
            self.console.print("[green]Платный embedding при проверке подключения не создавался.[/green]")

    def create_index(self) -> None:
        """Показать параметры и создать индекс только после подтверждения."""

        client = self._pinecone_client()
        if client.index_exists():
            info = client.create_index(confirmed=False)
            self._ok(f"Индекс {info.name} уже существует и переиспользован.")
            if info.warning:
                self.console.print(f"[yellow]{escape(info.warning)}[/yellow]")
            self.console.print(
                f"Размерность {info.dimension}, метрика {info.metric}, "
                f"{info.cloud}/{info.region}, ready={info.ready}."
            )
            return
        self.console.print(escape(client.describe_create_plan()))
        if not self._confirm("Создать этот индекс Pinecone?"):
            self.console.print("[yellow]Создание индекса отменено.[/yellow]")
            return
        info = client.create_index(confirmed=True)
        self._ok(f"Индекс {info.name} создан и готов.")
        self.console.print(
            f"Размерность {info.dimension}, метрика {info.metric}, "
            f"{info.cloud}/{info.region}."
        )

    def test_embedding(self) -> None:
        """Создать один демонстрационный вектор после подтверждения оплаты."""

        client = self._embedding_client()
        description = client.describe_paid_call("тестовый embedding одной фразы", 1)
        self._authorize_paid(description)
        result = client.run_demo(paid_confirmed=True)
        self.console.print(render_embedding_test(result))
        self._ok("Статус проверки: вектор прошёл проверку.")

    def upload_dataset(self) -> None:
        """Загрузить 30 фраз, не оплачивая повторно неизменённые записи."""

        service = self._dataset_service()
        plan = service.plan_upload()
        self.console.print(render_upload_plan(plan))
        foreign_confirmed = True
        if plan.foreign_ids:
            preview = ", ".join(plan.foreign_ids[:20])
            self.console.print(
                "[yellow]В namespace есть записи другого проекта. Они не будут удалены. "
                f"Совпадающие ID могут быть перезаписаны: {escape(preview)}[/yellow]"
            )
            foreign_confirmed = self._confirm("Продолжить загрузку только записей этого проекта?")
            if not foreign_confirmed:
                self.console.print("[yellow]Загрузка отменена. Данные не изменялись.[/yellow]")
                return
        if plan.pending:
            batches = _batch_count(len(plan.pending), self._require_settings().embedding_batch_size)
            description = self._embedding_client().describe_paid_call(
                "загрузка базы знаний",
                batches,
            )
            self._authorize_paid(description)
        else:
            self.console.print(
                "[green]Все записи уже совпадают с индексом. Повторные embeddings не создаются.[/green]"
            )

        def on_progress(done: int, total: int, stage: str) -> None:
            self.console.print(f"[cyan]{escape(stage)}: {done}/{total}[/cyan]")

        try:
            result = service.upload_dataset(
                plan,
                paid_confirmed=bool(plan.pending),
                foreign_confirmed=foreign_confirmed,
                on_progress=on_progress,
            )
        except PartialUploadError as exc:
            self._error(str(exc))
            return
        self.console.print(render_upload_result(result))
        self._ok("Загрузка подтверждена.")

    def show_stats(self) -> None:
        """Показать счётчики индекса."""

        stats = self._pinecone_client().get_index_stats()
        self.console.print(render_stats(stats))

    def find_by_id(self) -> None:
        """Найти исходный текст по стабильному ID."""

        record_id = self._ask("ID записи")
        record = self._search_service().get_by_id(record_id)
        if record is None:
            self.console.print("[yellow]Запись с таким ID в namespace не найдена.[/yellow]")
            return
        self.console.print(render_record(record))

    def search_query(self) -> None:
        """Выполнить один семантический запрос."""

        query = self._ask("Поисковый запрос")
        raw_top_k = self._ask(
            f"top_k (Enter = {self._require_settings().search_top_k})"
        ).strip()
        top_k = None
        if raw_top_k:
            if not raw_top_k.isdigit():
                self._error("top_k должен быть целым числом от 1 до максимального значения.")
                return
            top_k = int(raw_top_k)
        raw_category = self._ask("Категория или Enter для поиска по всем").strip()
        self._search_service().validate_request(query, top_k, raw_category or None)
        description = self._embedding_client().describe_paid_call("семантический поиск", 1)
        self._authorize_paid(description)
        result = self._search_service().search(
            query,
            top_k=top_k,
            category=raw_category or None,
            paid_confirmed=True,
        )
        self.console.print(render_search(result))
        if not result.hits:
            self.console.print("[yellow]Pinecone не вернул совпадений.[/yellow]")
            return
        self.console.print(render_hits(result.hits))

    def run_controls(self) -> None:
        """Запустить пять контрольных запросов и сохранить результат в сессии."""

        dataset = self._dataset_service().load_dataset()
        evaluation = self._evaluation_service()
        queries = evaluation.load_queries(
            (record.id for record in dataset),
            (record.text for record in dataset),
        )
        confirmed = evaluation.preflight()
        description = self._embedding_client().describe_paid_call(
            "пять контрольных семантических запросов без фильтра категории",
            len(queries),
        )
        self.console.print(
            "Контрольные запросы выполняются с top_k="
            f"{CONTROL_TOP_K}. Ожидаемые ID используются только для оценки."
        )
        self._authorize_paid(description)
        report = evaluation.run(
            queries,
            paid_confirmed=True,
            confirmed_records=confirmed,
            executed_at=datetime.now().astimezone(),
        )
        self.last_report = report
        for item in report.evaluations:
            self.console.print(f"[bold]{escape(item.query_id)}[/bold] {escape(item.query)}")
            if item.error:
                self._error(item.error)
                continue
            if not item.hits:
                self.console.print("[yellow]Совпадений нет.[/yellow]")
            else:
                self.console.print(render_hits(item.hits))
        self.console.print(render_control_summary(report))
        for line in report.conclusions:
            self.console.print(escape(line))

    def export_results(self) -> None:
        """Сохранить уже полученные результаты без новых API-запросов."""

        if self.last_report is None:
            self.console.print(
                "[yellow]В текущей сессии нет результатов контрольного поиска. "
                "Повторные платные запросы для экспорта не выполняются, "
                "фиктивный отчёт не создаётся.[/yellow]"
            )
            return
        json_path, markdown_path = self._report_service().export(self.last_report)
        self._ok("Отчёт сохранён.")
        self.console.print(escape(str(json_path.name)))
        self.console.print(escape(str(markdown_path.name)))

    def _authorize_paid(self, description: str) -> None:
        settings = self._require_settings()
        self.console.print(escape(description))
        if not settings.allow_paid_embeddings:
            from services.exceptions import PaidOperationNotAllowedError

            raise PaidOperationNotAllowedError(
                "ALLOW_PAID_EMBEDDINGS=false. Запрос к платной или неоценённой модели "
                "заблокирован. Флаг автоматически не включается."
            )
        if not self._confirm("Выполнить платную операцию?"):
            from services.exceptions import PaidOperationNotAllowedError

            raise PaidOperationNotAllowedError("Операция отменена пользователем.")

    def _confirm(self, prompt: str) -> bool:
        answer = self._ask(prompt + " (yes/no)").strip().lower()
        return answer in {"y", "yes", "д", "да"}

    def _ask(self, prompt: str) -> str:
        return self._input(prompt)

    def _console_input(self, prompt: str) -> str:
        return self.console.input(f"[bold]{escape(prompt)}:[/bold] ")

    def _require_settings(self) -> AppSettings:
        if self.config_error:
            from services.exceptions import ConfigurationError

            raise ConfigurationError(self.config_error)
        if self.settings is None:
            from services.exceptions import ConfigurationError

            raise ConfigurationError("Конфигурация не загружена.")
        return self.settings

    def _embedding_client(self) -> EmbeddingClient:
        self._require_settings()
        if self.embeddings is None:
            raise RuntimeError("Embedding-клиент не инициализирован.")
        return self.embeddings

    def _pinecone_client(self) -> PineconeClient:
        self._require_settings()
        if self.pinecone is None:
            raise RuntimeError("Клиент Pinecone не инициализирован.")
        return self.pinecone

    def _dataset_service(self) -> DatasetService:
        self._require_settings()
        if self.dataset is None:
            raise RuntimeError("Сервис набора данных не инициализирован.")
        return self.dataset

    def _search_service(self) -> SearchService:
        self._require_settings()
        if self.search is None:
            raise RuntimeError("Сервис поиска не инициализирован.")
        return self.search

    def _evaluation_service(self) -> EvaluationService:
        self._require_settings()
        if self.evaluation is None:
            raise RuntimeError("Сервис оценки не инициализирован.")
        return self.evaluation

    def _report_service(self) -> ReportService:
        self._require_settings()
        if self.reports is None:
            raise RuntimeError("Сервис отчётов не инициализирован.")
        return self.reports

    def _ok(self, message: str) -> None:
        self.console.print(f"[green]{escape(message)}[/green]")

    def _error(self, message: str) -> None:
        self.console.print(f"[red]Ошибка:[/red] {escape(message)}")


def _batch_count(total: int, batch_size: int) -> int:
    if total <= 0:
        return 0
    return (total + batch_size - 1) // batch_size
