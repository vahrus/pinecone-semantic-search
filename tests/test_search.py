"""Проверки поиска и оценки."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from services.evaluation_service import EvaluationService, score_query, summarize
from services.exceptions import QueryValidationError, SearchError
from services.schemas import ControlQuery, QueryEvaluation, SearchHit, SearchResult
from services.search_service import SearchService
from tests.conftest import make_settings


class FakeEmbeddings:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def get_embedding(self, text: str, *, paid_confirmed: bool):
        assert paid_confirmed is True
        self.texts.append(text)
        return [0.4] * 1536

    def validate_embedding(self, vector):
        assert len(vector) == 1536
        return list(vector)


class FakePinecone:
    def __init__(self) -> None:
        self.count = 30
        self.connected = 0
        self.queries: list[dict] = []
        self.records = {
            "rag-001": type("R", (), {
                "id": "rag-001",
                "text": "исходный текст",
                "category": "rag",
                "source": "avahrus_educational_dataset",
                "embedding_model": "openai/text-embedding-3-small",
                "embedding_provider": "openrouter",
                "embedding_dimension": 1536,
                "project": "avahrus-semantic-search",
            })()
        }

    def connect_to_index(self):
        self.connected += 1

    def get_index_stats(self):
        from services.schemas import IndexStats

        return IndexStats("avahrus-knowledge", 1536, self.count, "vpg02", self.count, "cosine")

    def search_vectors(self, vector, top_k, category=None):
        self.queries.append({"top_k": top_k, "category": category, "size": len(vector)})
        rows = [
            {"id": "rag-004", "score": 0.2, "text": "регламенты", "category": "rag", "source": "s"},
            {"id": "rag-001", "score": 0.9, "text": "база знаний", "category": "rag", "source": "s"},
            {"id": "automation-001", "score": 0.4, "text": "рутина", "category": "automation", "source": "s"},
        ]
        if category:
            rows = [row for row in rows if row["category"] == category]
        if not self.count:
            return []
        return rows[:top_k]

    def fetch_vector(self, record_id: str):
        return self.records.get(record_id)


def _search(tmp_path, count: int = 30):
    settings = make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="true")
    embeddings = FakeEmbeddings()
    pinecone = FakePinecone()
    pinecone.count = count
    return SearchService(settings, embeddings, pinecone), embeddings, pinecone


def test_search_sorts_real_rows_and_keeps_metadata(tmp_path) -> None:
    service, embeddings, pinecone = _search(tmp_path)
    result = service.search("Как устроена база знаний компании?", top_k=3, paid_confirmed=True)
    assert [hit.id for hit in result.hits] == ["rag-001", "automation-001", "rag-004"]
    assert result.hits[0].rank == 1
    assert f"{result.hits[0].score:.6f}" == "0.900000"
    assert embeddings.texts == ["Как устроена база знаний компании?"]
    assert pinecone.queries[0]["category"] is None
    filtered = service.search("поиск", category="rag", paid_confirmed=True)
    assert {hit.category for hit in filtered.hits} == {"rag"}
    assert pinecone.queries[-1]["category"] == "rag"


def test_empty_query_bad_top_k_and_empty_namespace(tmp_path) -> None:
    service, embeddings, _ = _search(tmp_path)
    with pytest.raises(SearchError, match="пустым"):
        service.search("  ", paid_confirmed=True)
    with pytest.raises(SearchError, match="top_k"):
        service.search("запрос", top_k=0, paid_confirmed=True)
    with pytest.raises(SearchError, match="top_k"):
        service.search("запрос", top_k=True, paid_confirmed=True)  # type: ignore[arg-type]
    empty, embeddings2, _ = _search(tmp_path, count=0)
    with pytest.raises(SearchError, match="нет записей"):
        empty.search("запрос", paid_confirmed=True)
    assert embeddings.texts == []
    assert embeddings2.texts == []


def test_empty_pinecone_response_is_not_replaced(tmp_path) -> None:
    service, _, pinecone = _search(tmp_path)
    pinecone.search_vectors = lambda vector, top_k, category=None: []
    result = service.search("ничего похожего", paid_confirmed=True)
    assert result.hits == []


def test_get_by_id(tmp_path) -> None:
    service, _, _ = _search(tmp_path)
    assert service.get_by_id("rag-001").text == "исходный текст"
    assert service.get_by_id("missing") is None
    with pytest.raises(SearchError, match="ID"):
        service.get_by_id("  ")


class ScriptedSearch:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.count = 30

    def namespace_count(self):
        return self.count

    def search(self, query, top_k=None, category=None, *, paid_confirmed):
        self.calls.append({"query": query, "top_k": top_k, "category": category, "paid": paid_confirmed})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return SearchResult(query, top_k or 3, category, response, 0.25)


def _hit(record_id: str, score: float, category: str) -> SearchHit:
    return SearchHit(1, record_id, score, category, f"текст {record_id}", "avahrus_educational_dataset")


def test_control_queries_are_not_filtered_by_expected_category() -> None:
    settings = make_settings()
    dataset_ids = ["rag-001", "rag-004", "automation-001", "automation-004", "assistant-001", "integration-001", "integration-004", "integration-005", "document-001"]
    search = ScriptedSearch([
        [_hit("rag-004", 0.8, "rag")],
        [_hit("automation-001", 0.7, "automation")],
        [_hit("assistant-001", 0.6, "assistant")],
        [_hit("document-001", 0.5, "document")],
        SearchError("временный сбой"),
    ])
    service = EvaluationService(settings, search)  # type: ignore[arg-type]
    records = service.load_queries(dataset_ids, ["другая фраза"])
    assert len(records) == 5
    report = service.run(
        records,
        paid_confirmed=True,
        confirmed_records=30,
        executed_at=datetime(2026, 12, 7, tzinfo=timezone.utc),
    )
    assert all(call["category"] is None for call in search.calls)
    assert all(call["top_k"] == 3 for call in search.calls)
    assert report.summary.failed_queries == 1
    assert report.summary.quality_denominator == 5
    assert report.summary.successful_queries == 4
    assert report.evaluations[-1].reciprocal_rank == 0
    assert report.evaluations[-1].hit_at_3 is False
    assert report.observed is True


def test_metrics_include_misses_and_errors() -> None:
    query = ControlQuery("query-001", "вопрос", "rag", ("rag-001", "rag-004"))
    hit = score_query(query, [_hit("rag-004", 0.4, "rag"), _hit("rag-001", 0.9, "rag")], elapsed_seconds=0.2, error=None)
    assert hit.hit_at_1 is True
    assert hit.hit_at_3 is True
    assert hit.top1_category_match is True
    assert hit.reciprocal_rank == 1
    miss = score_query(query, [_hit("analytics-001", 0.99, "analytics")], elapsed_seconds=0.1, error=None)
    assert miss.hit_at_1 is False
    assert miss.hit_at_3 is False
    assert miss.reciprocal_rank == 0
    failed = QueryEvaluation(
        "query-002", "вопрос", "automation", ("automation-001",), (), False, False, False, 0.0, 0, 0.0, "сбой"
    )
    summary = summarize([hit, miss, failed])
    assert summary.quality_denominator == 3
    assert summary.mrr == pytest.approx(1 / 3)
    assert summary.hit_rate_at_3 == pytest.approx(1 / 3)
    assert summary.timing_denominator == 2
    assert summary.average_elapsed_seconds == pytest.approx(0.15)


def test_query_file_validation(tmp_path) -> None:
    settings = make_settings(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test_queries.json").write_text("{", encoding="utf-8")
    service = EvaluationService(settings, ScriptedSearch([]))  # type: ignore[arg-type]
    with pytest.raises(QueryValidationError, match="JSON"):
        service.load_queries(["rag-001"], [])
    (tmp_path / "data" / "test_queries.json").write_text(
        '[{"id":"query-001","query":"Как устроена база?","expected_category":"rag","expected_ids":["missing"]}]',
        encoding="utf-8",
    )
    with pytest.raises(QueryValidationError, match="отсутствует"):
        service.load_queries(["rag-001"], ["другой текст"])


def test_preflight_blocks_empty_namespace() -> None:
    search = ScriptedSearch([])
    search.count = 0
    service = EvaluationService(make_settings(), search)  # type: ignore[arg-type]
    with pytest.raises(SearchError, match="нет записей"):
        service.preflight()
