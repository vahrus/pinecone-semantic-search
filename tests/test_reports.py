"""Проверки EvaluationService, отчётов и CLI."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone
from io import StringIO

import pytest
from rich.console import Console

from cli.menu import Application
from services.evaluation_service import build_conclusions, summarize
from services.exceptions import PaidOperationNotAllowedError, ReportError
from services.report_service import ReportService
from services.schemas import (
    ControlReport,
    EvaluationSummary,
    QueryEvaluation,
    SearchHit,
    SearchResult,
    StoredRecord,
    UploadPlan,
    UploadResult,
)
from tests.conftest import OPENROUTER_KEY, PINECONE_KEY, make_settings


def _summary() -> EvaluationSummary:
    return EvaluationSummary(
        total_queries=1,
        successful_queries=1,
        failed_queries=0,
        top1_category_matches=1,
        hit_at_1_count=1,
        hit_at_3_count=1,
        top1_category_accuracy=1.0,
        hit_rate_at_1=1.0,
        hit_rate_at_3=1.0,
        mrr=1.0,
        average_elapsed_seconds=0.2,
        quality_denominator=1,
        timing_denominator=1,
    )


def _report(observed: bool = True) -> ControlReport:
    evaluation = QueryEvaluation(
        query_id="query-001",
        query="Как научить нейросеть отвечать по внутренним инструкциям компании?",
        expected_category="rag",
        expected_ids=("rag-001", "rag-004"),
        hits=(
            SearchHit(1, "rag-001", 0.8123456, "rag", "Корпоративная база знаний и регламенты."),
        ),
        top1_category_match=True,
        hit_at_1=True,
        hit_at_3=True,
        reciprocal_rank=1.0,
        returned_count=1,
        elapsed_seconds=0.2,
    )
    summary = _summary()
    return ControlReport(
        observed=observed,
        executed_at=datetime(2026, 12, 7, 18, 30, tzinfo=timezone.utc),
        provider="openrouter",
        model="openai/text-embedding-3-small",
        dimension=1536,
        index_name="avahrus-knowledge",
        namespace="vpg02",
        metric="cosine",
        confirmed_records=30,
        evaluations=[evaluation],
        summary=summary,
        conclusions=build_conclusions(summary),
    )


def test_report_writes_json_and_markdown_with_cyrillic(tmp_path) -> None:
    settings = replace(make_settings(tmp_path), reports_dir=tmp_path / "reports")
    service = ReportService(settings)
    moment = datetime(2026, 12, 7, 18, 45, 10)
    json_path, markdown_path = service.export(_report(), moment=moment)
    assert json_path.name == "search_results_20261207_184510.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert payload["observed"] is True
    assert payload["queries"][0]["results"][0]["score"] == 0.8123456
    assert payload["queries"][0]["results"][0]["text"].startswith("Корпоративная")
    assert "нейросеть" in markdown
    assert "0.812346" in markdown
    assert payload["pinecone"]["confirmed_records"] == 30
    assert OPENROUTER_KEY not in json_path.read_text(encoding="utf-8")
    assert PINECONE_KEY not in markdown
    assert "api_key" not in payload


def test_report_refuses_unobserved_and_filesystem_errors(tmp_path) -> None:
    settings = replace(make_settings(tmp_path), reports_dir=tmp_path / "reports")
    service = ReportService(settings)
    with pytest.raises(ReportError, match="фактически"):
        service.export(_report(observed=False))
    blocker = tmp_path / "blocked"
    blocker.write_text("not a directory", encoding="utf-8")
    broken = replace(settings, reports_dir=blocker / "reports")
    with pytest.raises(ReportError, match="сохранить"):
        ReportService(broken).export(_report())


def test_low_metrics_are_reported_honestly() -> None:
    summary = summarize(
        [
            QueryEvaluation(
                "query-001",
                "вопрос",
                "rag",
                ("rag-001",),
                (SearchHit(1, "analytics-001", 0.2, "analytics", "мимо"),),
                False,
                False,
                False,
                0.0,
                1,
                0.1,
            )
        ]
    )
    text = " ".join(build_conclusions(summary))
    assert "не достигнут" in text
    assert "промышленной RAG-системы" in text


class FakeEmbedding:
    def __init__(self) -> None:
        self.demo_calls = 0

    def describe_paid_call(self, action: str, request_count: int) -> str:
        return f"{action}: {request_count}"

    def check_connection(self):
        from services.schemas import ConnectionCheck

        return ConnectionCheck(True, "openrouter", "openai/text-embedding-3-small", True, False, "Каталог доступен")

    def run_demo(self, *, paid_confirmed: bool):
        self.demo_calls += 1
        from services.schemas import EmbeddingTestResult

        return EmbeddingTestResult(DEMO, "openrouter", "openai/text-embedding-3-small", 1536, [0.1] * 10, 0.01, True)


class FakePinecone:
    def __init__(self, exists: bool = True) -> None:
        self.exists = exists
        self.created = []

    def check_connection(self):
        return ["avahrus-knowledge"] if self.exists else []

    def index_exists(self):
        return self.exists

    def describe_create_plan(self):
        return "Имя: avahrus-knowledge"

    def create_index(self, *, confirmed: bool):
        self.created.append(confirmed)
        from services.schemas import IndexInfo

        return IndexInfo("avahrus-knowledge", 1536, "cosine", "aws", "us-east-1", True, confirmed, None)

    def get_index_stats(self):
        from services.schemas import IndexStats

        return IndexStats("avahrus-knowledge", 1536, 30, "vpg02", 30, "cosine")


class FakeDataset:
    def load_dataset(self):
        from services.schemas import KnowledgeRecord

        return [KnowledgeRecord("rag-001", "исходная фраза базы", "rag", "avahrus_educational_dataset")]

    def plan_upload(self):
        return UploadPlan(30, {"rag": 5}, [], ["rag-001"], [], 30, "openrouter", "openai/text-embedding-3-small")

    def upload_dataset(self, plan, *, paid_confirmed, foreign_confirmed, on_progress=None):
        assert paid_confirmed is False
        return UploadResult(30, 0, 30, 0, 30, [], 30, True)


class FakeSearch:
    def __init__(self) -> None:
        self.calls = []

    def namespace_count(self):
        return 30

    def validate_request(self, query, top_k=None, category=None):
        if not query.strip():
            from services.exceptions import SearchError

            raise SearchError("Поисковый запрос не может быть пустым.")

    def search(self, query, top_k=None, category=None, *, paid_confirmed):
        self.calls.append(query)
        return SearchResult(
            query,
            top_k or 3,
            category,
            [SearchHit(1, "rag-001", 0.5, "rag", "найденный текст")],
            0.05,
        )

    def get_by_id(self, record_id: str):
        if record_id.strip() == "rag-001":
            return StoredRecord("rag-001", "исходный текст", "rag", "src", "model", "openrouter", 1536, "avahrus-semantic-search")
        return None


class FakeEvaluation:
    def __init__(self, search) -> None:
        self.search = search

    def load_queries(self, ids, texts):
        from services.schemas import ControlQuery

        return [ControlQuery("query-001", "контрольный вопрос", "rag", ("rag-001",))]

    def preflight(self):
        return 30

    def run(self, queries, *, paid_confirmed, confirmed_records, executed_at):
        result = self.search.search(queries[0].query, top_k=3, category=None, paid_confirmed=paid_confirmed)
        evaluation = QueryEvaluation(
            queries[0].id,
            queries[0].query,
            queries[0].expected_category,
            queries[0].expected_ids,
            tuple(result.hits),
            True,
            True,
            True,
            1.0,
            1,
            result.elapsed_seconds,
        )
        summary = summarize([evaluation])
        return ControlReport(
            True,
            executed_at,
            "openrouter",
            "openai/text-embedding-3-small",
            1536,
            "avahrus-knowledge",
            "vpg02",
            "cosine",
            confirmed_records,
            [evaluation],
            summary,
            build_conclusions(summary),
        )


class FakeReports:
    def __init__(self) -> None:
        self.calls = 0
        self.paths = None

    def export(self, report, *, moment=None):
        self.calls += 1
        from pathlib import Path

        return Path("search_results_demo.json"), Path("search_results_demo.md")


DEMO = "Искусственный интеллект помогает компаниям автоматизировать рутинные бизнес-процессы"


def _app(tmp_path, answers: list[str], **services):
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=120, color_system=None)
    settings = make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="true")
    cursor = iter(answers)

    def ask(_prompt: str) -> str:
        return next(cursor)

    application = Application(
        settings,
        console=console,
        input_func=ask,
        embedding_client=services.get("embedding", FakeEmbedding()),
        pinecone_client=services.get("pinecone", FakePinecone()),
        dataset_service=services.get("dataset", FakeDataset()),
        search_service=services.get("search", FakeSearch()),
        evaluation_service=services.get("evaluation"),
        report_service=services.get("reports", FakeReports()),
    )
    if application.evaluation is None or not isinstance(services.get("evaluation"), FakeEvaluation):
        application.evaluation = services.get("evaluation", FakeEvaluation(application.search))
    return application, buffer


def test_menu_exit_and_invalid_input(tmp_path) -> None:
    application, buffer = _app(tmp_path, ["7x", "0"])
    application.run()
    text = buffer.getvalue()
    assert "AVAHRUS SEMANTIC SEARCH" in text
    assert "Проверить подключение к API" in text
    assert "Неизвестный пункт" in text
    assert "Выход" in text


def test_eof_exits(tmp_path) -> None:
    application, buffer = _app(tmp_path, [])
    application._input = lambda _prompt: (_ for _ in ()).throw(EOFError())
    application.run()
    assert "Выход" in buffer.getvalue()


def test_missing_configuration_blocks_network_action(tmp_path) -> None:
    buffer = StringIO()
    console = Console(file=buffer, force_terminal=False, width=100, color_system=None)
    application = Application(
        None,
        config_error="Файл .env не найден. Сетевые операции недоступны.",
        console=console,
        input_func=lambda _prompt: "1" if not getattr(lambda _prompt: "1", "_used", False) else "0",
    )
    answers = iter(["1", "0"])
    application._input = lambda _prompt: next(answers)
    application.run()
    assert "Файл .env не найден" in buffer.getvalue()


def test_paid_confirmation_and_refusal(tmp_path) -> None:
    embedding = FakeEmbedding()
    application, buffer = _app(tmp_path, ["3", "no", "0"], embedding=embedding)
    application.run()
    assert embedding.demo_calls == 0
    assert "отменена пользователем" in buffer.getvalue()
    blocked_settings = make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="false")
    buffer2 = StringIO()
    blocked = Application(
        blocked_settings,
        console=Console(file=buffer2, force_terminal=False, width=100, color_system=None),
        input_func=lambda _prompt: next(iter(["3", "0"])),
        embedding_client=embedding,
        pinecone_client=FakePinecone(),
        dataset_service=FakeDataset(),
        search_service=FakeSearch(),
        evaluation_service=FakeEvaluation(FakeSearch()),
        report_service=FakeReports(),
    )
    answers = iter(["3", "0"])
    blocked._input = lambda _prompt: next(answers)
    blocked.run()
    assert "ALLOW_PAID_EMBEDDINGS=false" in buffer2.getvalue()
    assert embedding.demo_calls == 0


def test_export_does_not_repeat_api_calls(tmp_path) -> None:
    reports = FakeReports()
    search = FakeSearch()
    application, buffer = _app(tmp_path, ["9", "0"], reports=reports, search=search)
    application.run()
    assert reports.calls == 0
    assert search.calls == []
    text = " ".join(buffer.getvalue().split())
    assert "фиктивный отчёт не создаётся" in text


def test_successful_menu_flow_exports_existing_results(tmp_path) -> None:
    embedding = FakeEmbedding()
    search = FakeSearch()
    reports = FakeReports()
    pinecone = FakePinecone(exists=True)
    application, buffer = _app(
        tmp_path,
        ["1", "2", "3", "yes", "4", "5", "6", "rag-001", "7", "как автоматизировать", "", "", "yes", "8", "yes", "9", "0"],
        embedding=embedding,
        search=search,
        reports=reports,
        pinecone=pinecone,
        evaluation=FakeEvaluation(search),
    )
    application.evaluation = FakeEvaluation(search)
    application.run()
    text = buffer.getvalue()
    assert embedding.demo_calls == 1
    assert "вектор прошёл проверку" in text
    assert "исходный текст" in text
    assert "rag-001" in text
    assert reports.calls == 1
    assert pinecone.created == [False]
    assert OPENROUTER_KEY not in text
    assert PINECONE_KEY not in text


def test_user_can_cancel_index_creation(tmp_path) -> None:
    pinecone = FakePinecone(exists=False)
    application, buffer = _app(tmp_path, ["2", "no", "0"], pinecone=pinecone)
    application.run()
    assert pinecone.created == []
    assert "отменено" in buffer.getvalue()


def test_authorize_paid_raises_when_flag_disabled(tmp_path) -> None:
    application, _ = _app(tmp_path, [])
    application.settings = replace(application.settings, allow_paid_embeddings=False)
    with pytest.raises(PaidOperationNotAllowedError):
        application._authorize_paid("описание")
