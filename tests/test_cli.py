"""Граничные сценарии CLI, повторов и проверок данных."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.exceptions import (
    DatasetValidationError,
    IndexConfigurationError,
    PartialUploadError,
    PineconeConnectionError,
    QueryValidationError,
    SearchError,
)
from services.retries import call_with_retry, retry_delay
from services.schemas import KnowledgeRecord, UploadPlan, UploadResult
from tests.conftest import full_dataset, make_settings, write_dataset
from tests.test_dataset import _service
from tests.test_embeddings import FakeEmbeddingsAPI, _client
from tests.test_pinecone import ResponseError, _pinecone, _record
from tests.test_reports import FakeDataset, FakeEvaluation, FakePinecone as MenuPinecone, FakeSearch, _app
from tests.test_search import ScriptedSearch, _search


class BrokenHeaders:
    def get(self, _key):
        raise RuntimeError("headers")


def test_retry_helpers_cover_backoff_rules() -> None:
    with pytest.raises(ValueError):
        call_with_retry(
            lambda: None,
            attempts=0,
            sleeper=lambda _seconds: None,
            is_retryable=lambda _exc: True,
            delay_for=lambda _exc, _attempt: 0,
        )
    with pytest.raises(SearchError):
        call_with_retry(
            lambda: (_ for _ in ()).throw(SearchError("стоп")),
            attempts=3,
            sleeper=lambda _seconds: None,
            is_retryable=lambda _exc: True,
            delay_for=lambda _exc, _attempt: 0,
        )
    assert retry_delay(SimpleNamespace(response=None, headers=None), 5) == 8.0
    assert retry_delay(SimpleNamespace(response=SimpleNamespace(headers=BrokenHeaders())), 0) == 0.5
    assert retry_delay(SimpleNamespace(headers={"retry-after": "нет"}), 0) == 0.5
    assert retry_delay(SimpleNamespace(headers={"retry-after": "-1"}), 0) == 0.5
    assert retry_delay(SimpleNamespace(headers={"Retry-After": "40"}), 0) == 30.0


def test_embedding_response_shapes(tmp_path) -> None:
    client, _ = _client(tmp_path, FakeEmbeddingsAPI(data=[]))
    with pytest.raises(Exception, match="пустой список"):
        client.get_embedding("фраза", paid_confirmed=True)
    client, _ = _client(tmp_path, FakeEmbeddingsAPI(data=[{"index": "bad", "embedding": [0.2] * 1536}]))
    with pytest.raises(Exception, match="индекс"):
        client.get_embedding("фраза", paid_confirmed=True)
    client, _ = _client(tmp_path, FakeEmbeddingsAPI(data=[{"index": 0}]))
    with pytest.raises(Exception, match="отсутствует вектор"):
        client.get_embedding("фраза", paid_confirmed=True)
    client, _ = _client(tmp_path, FakeEmbeddingsAPI(data=[{"index": 5, "embedding": [0.2] * 1536}]))
    with pytest.raises(Exception, match="не покрывают"):
        client.get_embedding("фраза", paid_confirmed=True)
    client, _ = _client(tmp_path)
    with pytest.raises(Exception, match="последовательностью"):
        client.validate_embedding(object())
    with pytest.raises(Exception, match="нечисловое"):
        client.validate_embedding([True] + [0.1] * 1535)
    unknown = _client(tmp_path, OPENROUTER_EMBEDDING_MODEL="custom/unknown-model")[0]
    assert "не зафиксирован" in unknown.describe_paid_call("проверка", 1)


def test_pinecone_errors_and_document_shapes(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.create = lambda **_kwargs: (_ for _ in ()).throw(ResponseError("quota", 402))
    with pytest.raises(PineconeConnectionError, match="Лимит"):
        client.create_index(confirmed=True)

    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.error = ResponseError("missing", 404)
    with pytest.raises(IndexConfigurationError):
        client.list_indexes()

    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.error = ResponseError("bad", 400)
    with pytest.raises(IndexConfigurationError, match="параметры"):
        client.list_indexes()

    class RequestTimeout(Exception):
        pass

    client, fake, _ = _pinecone(tmp_path, API_MAX_RETRIES="0")
    fake.indexes.error = RequestTimeout("timeout")
    with pytest.raises(PineconeConnectionError, match="время ожидания"):
        client.list_indexes()

    client, fake, _ = _pinecone(tmp_path, API_MAX_RETRIES="0")
    fake.indexes.error = RuntimeError("network down")
    with pytest.raises(PineconeConnectionError, match="Не удалось"):
        client.list_indexes()

    client, fake, _ = _pinecone(tmp_path)
    with pytest.raises(IndexConfigurationError, match="не найден"):
        client.connect_to_index()
    assert client.upsert_vectors([]).accepted == 0
    fake.indexes.names = ["avahrus-knowledge"]
    fake.index_obj.describe_index_stats = lambda: SimpleNamespace(
        total_vector_count=0,
        dimension=None,
        namespaces={"vpg02": {"vector_count": 0}},
    )
    stats = client.get_index_stats()
    assert stats.dimension == 1536
    assert stats.namespace_vector_count == 0
    fake.documents.search = lambda **_kwargs: SimpleNamespace(
        matches=[{"id": "rag-001", "score": 0.5, "text": "текст", "category": "rag", "source": "s"}]
    )
    rows = client.search_vectors([0.2] * 1536, top_k=1)
    assert rows[0]["id"] == "rag-001"
    fake.index_obj.describe_index_stats = lambda: SimpleNamespace(
        total_vector_count=1,
        dimension=1536,
        namespaces={"vpg02": SimpleNamespace(vector_count=1)},
    )
    fake.documents.storage.clear()
    inspection = client.inspect_namespace()
    assert inspection.readable is False
    fake.documents.storage["vpg02"] = {
        "rag-001": {
            "_id": "rag-001",
            "text": "текст",
            "category": "rag",
            "source": "src",
            "embedding_model": "m",
            "embedding_provider": "openrouter",
            "embedding_dimension": "нет",
            "project": "avahrus-semantic-search",
        }
    }
    fake.index_obj.describe_index_stats = lambda: SimpleNamespace(
        total_vector_count=1,
        dimension=1536,
        namespaces={"vpg02": SimpleNamespace(vector_count=1)},
    )
    fetched = client.fetch_vector("rag-001")
    assert fetched is not None
    assert fetched.embedding_dimension is None
    assert client.upsert_vectors([_record()]).accepted == 1


def test_dataset_validation_edges(tmp_path) -> None:
    service, _, _, _ = _service(tmp_path, {"id": "rag-001"})
    with pytest.raises(DatasetValidationError, match="массивом"):
        service.load_dataset()
    payload = full_dataset()
    payload.append({**payload[0], "id": "extra-001", "text": "ещё одна уникальная фраза набора"})
    write_dataset(tmp_path, payload)
    with pytest.raises(DatasetValidationError, match="ровно 30"):
        service.load_dataset()
    payload = full_dataset()
    payload[0]["source"] = "other"
    write_dataset(tmp_path, payload)
    with pytest.raises(DatasetValidationError, match="Источник"):
        service.load_dataset()
    write_dataset(tmp_path, ["bad"])
    with pytest.raises(DatasetValidationError, match="объектом"):
        service.load_dataset()
    record = {**full_dataset()[0], "id": "  "}
    write_dataset(tmp_path, [record])
    with pytest.raises(DatasetValidationError, match="пустой ID"):
        service.load_dataset()
    payload = full_dataset()
    payload[0]["text"] = "   "
    write_dataset(tmp_path, payload)
    with pytest.raises(DatasetValidationError, match="пустой текст"):
        service.load_dataset()
    service, embeddings, _, _ = _service(tmp_path)
    progress: list[str] = []
    plan = service.plan_upload()
    service.upload_dataset(
        plan,
        paid_confirmed=True,
        foreign_confirmed=True,
        on_progress=lambda _done, _total, stage: progress.append(stage),
    )
    assert "embed" in progress
    assert embeddings.calls
    unbalanced = full_dataset()
    unbalanced[5]["category"] = "rag"
    unbalanced[5]["id"] = "rag-099"
    unbalanced[5]["text"] = "Отдельная фраза про поиск по регламентам компании."
    write_dataset(tmp_path, unbalanced)
    with pytest.raises(DatasetValidationError, match="категории"):
        service.load_dataset()


def test_search_and_query_validation(tmp_path) -> None:
    service, _, _ = _search(tmp_path)
    with pytest.raises(SearchError, match="4000"):
        service.validate_request("я" * 4001)
    with pytest.raises(SearchError, match="Категория"):
        service.search("запрос", category="unknown", paid_confirmed=True)
    empty, _, _ = _search(tmp_path, count=0)
    with pytest.raises(SearchError, match="нет записей"):
        empty.validate_request("запрос")
    from services.evaluation_service import EvaluationService

    evaluation = EvaluationService(make_settings(tmp_path), ScriptedSearch([]))
    (tmp_path / "data").mkdir(exist_ok=True)
    queries = [
        {"id": " ", "query": "текст", "expected_category": "rag", "expected_ids": ["rag-001"]},
        {"id": "query-001", "query": " ", "expected_category": "rag", "expected_ids": ["rag-001"]},
        {"id": "query-001", "query": "Как устроена база?", "expected_category": "nope", "expected_ids": ["rag-001"]},
        {"id": "query-001", "query": "Как устроена база?", "expected_category": "rag", "expected_ids": []},
        {"id": "query-001", "query": "исходная фраза", "expected_category": "rag", "expected_ids": ["rag-001"]},
        {
            "id": "query-001",
            "query": "Как устроена база?",
            "expected_category": "rag",
            "expected_ids": ["rag-001", "rag-001"],
        },
    ]
    for item in queries:
        (tmp_path / "data" / "test_queries.json").write_text(
            __import__("json").dumps([item]),
            encoding="utf-8",
        )
        with pytest.raises(QueryValidationError):
            evaluation.load_queries(["rag-001"], ["исходная фраза"])
    (tmp_path / "data" / "test_queries.json").write_text("{}", encoding="utf-8")
    with pytest.raises(QueryValidationError, match="массивом"):
        evaluation.load_queries(["rag-001"], [])
    missing = tmp_path / "empty-root"
    missing.mkdir()
    evaluation.settings = make_settings(missing)
    with pytest.raises(QueryValidationError, match="не найден"):
        evaluation.load_queries([], [])


def test_config_edges(tmp_path) -> None:
    from config import load_settings

    env_file = tmp_path / ".env"
    env_file.write_text("EMBEDDING_PROVIDER=openai\nOPENAI_API_KEY=\nPINECONE_API_KEY=\n", encoding="utf-8")
    settings = load_settings(root=tmp_path, environ={"EMBEDDING_PROVIDER": "openai"}, env_file=env_file)
    with pytest.raises(Exception, match="не заполнен OPENAI_API_KEY"):
        settings.require_embedding()
    with pytest.raises(Exception, match="не заполнен PINECONE_API_KEY"):
        settings.require_pinecone()
    with pytest.raises(Exception, match="целым числом"):
        make_settings(tmp_path, EMBEDDING_BATCH_SIZE="abc")
    with pytest.raises(Exception, match="LOG_LEVEL"):
        make_settings(tmp_path, LOG_LEVEL="verbose")
    with pytest.raises(Exception, match="не может быть пустым"):
        make_settings(tmp_path, EMBEDDING_PROVIDER="openai", OPENAI_EMBEDDING_MODEL="   ")


def test_menu_edges(tmp_path) -> None:
    pinecone = MenuPinecone(exists=True)

    def create_index(*, confirmed: bool):
        from services.schemas import IndexInfo

        return IndexInfo("avahrus-knowledge", 1536, "cosine", "aws", "us-east-1", True, False, "регион отличается")

    pinecone.create_index = create_index
    application, buffer = _app(tmp_path, ["2", "1", "0"], pinecone=pinecone)
    application.pinecone.check_connection = lambda: []
    application.run()
    text = buffer.getvalue()
    assert "регион отличается" in text
    assert "список пуст" in text

    fresh = MenuPinecone(exists=False)
    created: list[bool] = []

    def create_new(*, confirmed: bool):
        from services.schemas import IndexInfo

        created.append(confirmed)
        return IndexInfo("avahrus-knowledge", 1536, "cosine", "aws", "us-east-1", True, True, None)

    fresh.create_index = create_new
    application, buffer = _app(tmp_path, ["2", "yes", "0"], pinecone=fresh)
    application.run()
    assert created == [True]
    assert "создан и готов" in buffer.getvalue()

    class PendingDataset(FakeDataset):
        def plan_upload(self):
            return UploadPlan(
                1,
                {"rag": 1},
                [KnowledgeRecord("rag-001", "новый текст", "rag", "avahrus_educational_dataset")],
                [],
                ["alien"],
                1,
                "openrouter",
                "openai/text-embedding-3-small",
            )

        def upload_dataset(self, plan, *, paid_confirmed, foreign_confirmed, on_progress=None):
            on_progress(1, 1, "embed")
            return UploadResult(1, 1, 0, 1, 1, [], 1, True)

    application, buffer = _app(tmp_path, ["4", "no", "0"], dataset=PendingDataset())
    application.run()
    assert "не изменялись" in buffer.getvalue()
    application, buffer = _app(tmp_path, ["4", "yes", "yes", "0"], dataset=PendingDataset())
    application.run()
    assert "Загрузка подтверждена" in buffer.getvalue()

    class PartialDataset(FakeDataset):
        def plan_upload(self):
            return UploadPlan(1, {"rag": 1}, [], [], [], 0, "openrouter", "model")

        def upload_dataset(self, plan, *, paid_confirmed, foreign_confirmed, on_progress=None):
            raise PartialUploadError("частично", processed=1, confirmed=0, failed_ids=["rag-001"])

    application, buffer = _app(tmp_path, ["4", "0"], dataset=PartialDataset())
    application.run()
    assert "частично" in buffer.getvalue()

    search = FakeSearch()

    def empty_search(query, top_k=None, category=None, *, paid_confirmed):
        from services.schemas import SearchResult

        return SearchResult(query, top_k or 3, category, [], 0.01)

    search.search = empty_search
    application, buffer = _app(tmp_path, ["7", "запрос", "abc", "0"], search=search)
    application.run()
    assert "top_k" in buffer.getvalue()
    application, buffer = _app(tmp_path, ["7", "запрос", "", "", "yes", "6", "missing", "0"], search=search)
    application.run()
    text = buffer.getvalue()
    assert "не вернул совпадений" in text
    assert "не найдена" in text

    application, buffer = _app(tmp_path, ["7", "0"], search=search)
    state = {"menu": True}

    def explode(prompt: str) -> str:
        if state["menu"]:
            state["menu"] = False
            return "7"
        if prompt.startswith("Поисковый"):
            raise RuntimeError("boom")
        return "0"

    application._input = explode
    application.run()
    assert "Внутренняя ошибка" in buffer.getvalue()


def test_control_errors_are_visible(tmp_path) -> None:
    search = FakeSearch()

    class BrokenEvaluation(FakeEvaluation):
        def run(self, queries, *, paid_confirmed, confirmed_records, executed_at):
            from dataclasses import replace

            report = super().run(
                queries,
                paid_confirmed=paid_confirmed,
                confirmed_records=confirmed_records,
                executed_at=executed_at,
            )
            failed = replace(
                report.evaluations[0],
                hits=(),
                error="сбой канала",
                top1_category_match=False,
                hit_at_1=False,
                hit_at_3=False,
                reciprocal_rank=0,
            )
            return replace(report, evaluations=[failed])

    application, buffer = _app(
        tmp_path,
        ["8", "yes", "0"],
        search=search,
        evaluation=BrokenEvaluation(search),
    )
    application.run()
    assert "сбой канала" in buffer.getvalue()


def test_report_shows_errors_and_empty_hits(tmp_path) -> None:
    from dataclasses import replace

    from services.report_service import ReportService
    from tests.test_reports import _report

    report = _report()
    failed = replace(report.evaluations[0], hits=(), error="обрыв", top1_category_match=False)
    summary = replace(
        report.summary,
        failed_queries=1,
        successful_queries=0,
        average_elapsed_seconds=None,
        timing_denominator=0,
    )
    broken = replace(report, evaluations=[failed], summary=summary, conclusions=["честный вывод"])
    settings = replace(make_settings(tmp_path), reports_dir=tmp_path / "reports")
    markdown = ReportService(settings).to_markdown(broken)
    assert "обрыв" in markdown
    assert "Совпадений нет" in markdown
    assert "не вычислялось" in markdown
    with pytest.raises(Exception, match="ни одного"):
        ReportService(settings).export(replace(broken, evaluations=[]))
