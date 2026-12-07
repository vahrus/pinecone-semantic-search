"""Проверки PineconeClient на подставном SDK."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from services.exceptions import (
    IndexConfigurationError,
    IndexNotReadyError,
    PineconeConnectionError,
)
from services.pinecone_client import PineconeClient
from services.schemas import PROJECT_MARKER, VectorRecord
from tests.conftest import make_settings


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


class ResponseError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code
        self.response = SimpleNamespace(headers={})


class FakeDocument:
    def __init__(self, data: dict):
        self._data = data

    @property
    def id(self) -> str:
        return self._data["_id"]

    @property
    def score(self) -> float:
        return float(self._data.get("_score", 0.0))

    def get(self, key: str, default=None):
        return self._data.get(key, default)


class FakeDocuments:
    def __init__(self) -> None:
        self.storage: dict[str, dict[str, dict]] = {}
        self.fail_ids: set[str] = set()
        self.searches: list[dict] = []
        self.upserts: list[list[dict]] = []

    def batch_upsert(self, *, namespace, documents, batch_size, show_progress, timeout, total_timeout):
        self.upserts.append(list(documents))
        failed = []
        bucket = self.storage.setdefault(namespace, {})
        for document in documents:
            if document["_id"] in self.fail_ids:
                failed.append(document)
            else:
                bucket[document["_id"]] = document
        return SimpleNamespace(
            successful_item_count=len(documents) - len(failed),
            failed_items=failed,
            timed_out=False,
        )

    def fetch(self, *, namespace, ids, include_fields):
        bucket = self.storage.get(namespace, {})
        documents = {}
        for record_id in ids:
            if record_id in bucket:
                payload = {"_id": record_id}
                payload.update(
                    {key: value for key, value in bucket[record_id].items() if key != "values"}
                )
                documents[record_id] = FakeDocument(payload)
        return SimpleNamespace(documents=documents)

    def search(self, **kwargs):
        self.searches.append(kwargs)
        namespace = kwargs["namespace"]
        category = None
        if kwargs.get("filter"):
            category = kwargs["filter"]["category"]["$eq"]
        matches = []
        for document in self.storage.get(namespace, {}).values():
            if category and document["category"] != category:
                continue
            matches.append(
                FakeDocument(
                    {
                        "_id": document["_id"],
                        "_score": 0.912345,
                        "text": document["text"],
                        "category": document["category"],
                        "source": document["source"],
                    }
                )
            )
        return SimpleNamespace(matches=matches[: kwargs["top_k"]])

    def list(self, *, namespace):
        for record_id in self.storage.get(namespace, {}):
            yield SimpleNamespace(id=record_id)


class FakeIndexes:
    def __init__(self) -> None:
        self.names: list[str] = []
        self.ready = True
        self.dimension = 1536
        self.metric = "cosine"
        self.cloud = "aws"
        self.region = "us-east-1"
        self.created: list[dict] = []
        self.error: Exception | None = None
        self.calls = {"list": 0, "exists": 0, "describe": 0, "create": 0}

    def list(self):
        self.calls["list"] += 1
        if self.error:
            raise self.error
        return [SimpleNamespace(name=name) for name in self.names]

    def exists(self, name: str) -> bool:
        self.calls["exists"] += 1
        if self.error and self.calls["exists"] == 1 and not self.names:
            raise self.error
        return name in self.names

    def describe(self, name: str):
        self.calls["describe"] += 1
        return SimpleNamespace(
            name=name,
            schema=SimpleNamespace(
                fields={
                    "values": SimpleNamespace(
                        type="dense_vector",
                        dimension=self.dimension,
                        metric=self.metric,
                    )
                }
            ),
            status=SimpleNamespace(ready=self.ready),
            deployment=SimpleNamespace(cloud=self.cloud, region=self.region),
        )

    def create(self, **kwargs):
        self.calls["create"] += 1
        self.created.append(kwargs)
        self.names.append(kwargs["name"])
        self.ready = True
        return self.describe(kwargs["name"])


class FakePinecone:
    def __init__(self) -> None:
        self.indexes = FakeIndexes()
        self.documents = FakeDocuments()
        self.index_obj = SimpleNamespace(
            documents=self.documents,
            describe_index_stats=self._stats,
        )

    def index(self, name: str):
        return self.index_obj

    def _stats(self):
        namespaces = {
            name: SimpleNamespace(vector_count=len(items))
            for name, items in self.documents.storage.items()
        }
        total = sum(len(items) for items in self.documents.storage.values())
        return SimpleNamespace(total_vector_count=total, dimension=1536, namespaces=namespaces)


def _pinecone(tmp_path, **overrides: str):
    fake = FakePinecone()
    clock = Clock()
    options = {
        "API_MAX_RETRIES": "1",
        "INDEX_READY_TIMEOUT_SECONDS": "1",
        "INDEX_SYNC_TIMEOUT_SECONDS": "1",
    }
    options.update(overrides)
    settings = make_settings(tmp_path, **options)
    client = PineconeClient(settings, fake, clock=clock.time, sleeper=clock.sleep)
    return client, fake, clock


def _record(record_id: str = "rag-001") -> VectorRecord:
    return VectorRecord(
        id=record_id,
        values=[0.1] * 1536,
        text="Текст записи",
        category="rag",
        source="avahrus_educational_dataset",
        embedding_model="openai/text-embedding-3-small",
        embedding_provider="openrouter",
        embedding_dimension=1536,
    )


def test_connection_lists_indexes_without_creating(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    assert client.check_connection() == ["avahrus-knowledge"]
    assert fake.indexes.created == []


def test_create_requires_confirmation_and_uses_starter_shape(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    with pytest.raises(IndexConfigurationError, match="подтверждения"):
        client.create_index(confirmed=False)
    assert fake.indexes.calls["create"] == 0
    info = client.create_index(confirmed=True)
    created = fake.indexes.created[0]
    assert info.created is True
    assert info.ready is True
    assert created["schema"]["fields"]["values"]["dimension"] == 1536
    assert created["schema"]["fields"]["values"]["metric"] == "cosine"
    assert created["deployment"]["deployment_type"] == "managed"
    assert created["deployment"]["region"] == "us-east-1"
    assert created["read_capacity"] == {"mode": "OnDemand"}
    assert created["timeout"] == -1
    assert not hasattr(fake.indexes, "delete")


def test_existing_index_is_reused(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    fake.indexes.region = "eu-west-1"
    info = client.create_index(confirmed=False)
    assert info.created is False
    assert fake.indexes.calls["create"] == 0
    assert info.warning is not None
    assert "не пересоздаётся" in info.warning


def test_dimension_and_metric_mismatch_stop(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    fake.indexes.dimension = 3
    with pytest.raises(IndexConfigurationError, match="размерность"):
        client.validate_index()
    fake.indexes.dimension = 1536
    fake.indexes.metric = "euclidean"
    with pytest.raises(IndexConfigurationError, match="метрика"):
        client.validate_index()
    assert fake.indexes.calls["create"] == 0


def test_ready_timeout(tmp_path) -> None:
    client, fake, clock = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    fake.indexes.ready = False
    with pytest.raises(IndexNotReadyError, match="Ready"):
        client.wait_until_ready()
    assert clock.now >= 1


def test_non_starter_region_is_not_switched(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path, PINECONE_REGION="eu-west-1")
    with pytest.raises(IndexConfigurationError, match="Starter"):
        client.create_index(confirmed=True)
    assert fake.indexes.calls["create"] == 0


def test_upsert_fetch_search_and_namespace(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    first = _record("rag-001")
    second = _record("automation-001")
    second = VectorRecord(
        id="automation-001",
        values=second.values,
        text="Автоматизация",
        category="automation",
        source=second.source,
        embedding_model=second.embedding_model,
        embedding_provider=second.embedding_provider,
        embedding_dimension=1536,
    )
    result = client.upsert_vectors([first, second])
    assert result.accepted == 2
    assert fake.documents.upserts[0][0]["_id"] == "rag-001"
    assert fake.documents.upserts[0][0]["project"] == PROJECT_MARKER
    assert client.fetch_vector("rag-001").text == "Текст записи"
    assert client.fetch_vector("missing") is None
    found = client.search_vectors([0.2] * 1536, top_k=2, category="automation")
    assert [row["id"] for row in found] == ["automation-001"]
    assert fake.documents.searches[0]["namespace"] == "vpg02"
    assert fake.documents.searches[0]["include_fields"]
    assert "values" not in fake.documents.searches[0]["include_fields"]
    stats = client.get_index_stats()
    assert stats.namespace_vector_count == 2
    inspection = client.inspect_namespace()
    assert inspection.foreign_ids == []
    assert set(inspection.ids) == {"rag-001", "automation-001"}


def test_partial_upsert_reports_failed_ids(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    fake.documents.fail_ids.add("rag-002")
    result = client.upsert_vectors([_record("rag-001"), _record("rag-002")])
    assert result.accepted == 1
    assert result.failed_ids == ["rag-002"]


def test_foreign_namespace_is_detected(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    fake.documents.storage["vpg02"] = {
        "other-1": {"_id": "other-1", "project": "foreign", "text": "чужое", "category": "rag"}
    }
    inspection = client.inspect_namespace()
    assert inspection.foreign_ids == ["other-1"]


def test_sync_timeout_returns_only_confirmed(tmp_path) -> None:
    client, fake, clock = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    confirmed = client.wait_until_synced(["rag-001"])
    assert confirmed == []
    assert clock.now >= 1


def test_auth_error_is_not_retried(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.error = ResponseError("unauthorized", 401)
    with pytest.raises(PineconeConnectionError, match="ключ"):
        client.list_indexes()
    assert fake.indexes.calls["list"] == 1


def test_query_dimension_guard(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)
    fake.indexes.names = ["avahrus-knowledge"]
    with pytest.raises(IndexConfigurationError, match="Размерность"):
        client.search_vectors([0.1, 0.2], top_k=1)


def test_sdk_disables_builtin_retries(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class Stub:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.indexes = SimpleNamespace(list=lambda: [])

    monkeypatch.setattr("pinecone.Pinecone", Stub)
    PineconeClient(make_settings(tmp_path, API_MAX_RETRIES="0")).check_connection()
    assert captured["retry_config"].max_retries == 0
    assert captured["source_tag"] == "avahrus-semantic-search"


def test_missing_vector_field_stops(tmp_path) -> None:
    client, fake, _ = _pinecone(tmp_path)

    def describe(name: str):
        return SimpleNamespace(
            name=name,
            schema=SimpleNamespace(fields={}),
            status=SimpleNamespace(ready=True),
            deployment=SimpleNamespace(cloud="aws", region="us-east-1"),
        )

    fake.indexes.describe = describe
    fake.indexes.names = ["avahrus-knowledge"]
    with pytest.raises(IndexConfigurationError, match="dense-поля"):
        client.validate_index()
