"""Проверки набора данных."""

from __future__ import annotations

import json

import pytest

from services.dataset_service import DatasetService
from services.exceptions import DatasetValidationError, NamespaceConflictError, PartialUploadError
from services.schemas import (
    ALLOWED_CATEGORIES,
    KnowledgeRecord,
    NamespaceInspection,
    StoredRecord,
    UploadPlan,
    UpsertBatchResult,
)
from tests.conftest import full_dataset, make_settings, sample_record, write_dataset


class FakeEmbeddings:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def get_embeddings(self, texts, *, paid_confirmed: bool):
        assert paid_confirmed is True
        self.calls.append(list(texts))
        return [[0.2] * 1536 for _ in texts]

    def validate_embedding(self, vector):
        if len(vector) != 1536:
            raise DatasetValidationError("плохой вектор")
        return list(vector)


class FakePinecone:
    def __init__(self) -> None:
        self.stored: dict[str, StoredRecord] = {}
        self.inspection = NamespaceInspection(0, [], [], True)
        self.upserted: list = []
        self.synced: list[str] = []
        self.fail_sync: set[str] = set()
        self.namespace_count = 30

    def connect_to_index(self):
        return None

    def inspect_namespace(self):
        return self.inspection

    def fetch_records(self, ids):
        return {record_id: self.stored[record_id] for record_id in ids if record_id in self.stored}

    def upsert_vectors(self, records):
        self.upserted.extend(records)
        failed = [record.id for record in records if record.id in self.fail_sync]
        return UpsertBatchResult(accepted=len(records) - len(failed), failed_ids=failed, timed_out=False)

    def wait_until_synced(self, ids):
        self.synced.extend(ids)
        return [record_id for record_id in ids if record_id not in self.fail_sync]

    def get_index_stats(self):
        from services.schemas import IndexStats

        return IndexStats("avahrus-knowledge", 1536, self.namespace_count, "vpg02", self.namespace_count, "cosine")


def _service(tmp_path, payload=None):
    if payload is None:
        payload = full_dataset()
    write_dataset(tmp_path, payload)
    settings = make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="true", EMBEDDING_BATCH_SIZE="10")
    embeddings = FakeEmbeddings()
    pinecone = FakePinecone()
    return DatasetService(settings, embeddings, pinecone), embeddings, pinecone, settings


def _stored(record: dict[str, str], settings) -> StoredRecord:
    return StoredRecord(
        id=record["id"],
        text=record["text"],
        category=record["category"],
        source=record["source"],
        embedding_model=settings.embedding_model,
        embedding_provider=settings.embedding_provider,
        embedding_dimension=1536,
        project="avahrus-semantic-search",
    )


def test_bundled_dataset_has_thirty_phrases() -> None:
    settings = make_settings()
    service = DatasetService(settings, FakeEmbeddings(), FakePinecone())
    records = service.load_dataset()
    stats = service.get_dataset_stats(records)
    assert stats["count"] == 30
    assert set(stats["categories"]) == set(ALLOWED_CATEGORIES)
    assert set(stats["categories"].values()) == {5}
    assert len({record.id for record in records}) == 30
    assert len({record.text for record in records}) == 30
    assert records[0].text.startswith("RAG позволяет")


def test_invalid_json_missing_fields_and_duplicates(tmp_path) -> None:
    service, _, _, _ = _service(tmp_path, [])
    (tmp_path / "data" / "knowledge_base.json").write_text("{", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="JSON"):
        service.load_dataset()
    write_dataset(tmp_path, [{"id": "rag-001"}])
    with pytest.raises(DatasetValidationError, match="обязательных"):
        service.load_dataset()
    payload = full_dataset()
    payload[1]["id"] = payload[0]["id"]
    write_dataset(tmp_path, payload)
    with pytest.raises(DatasetValidationError, match="Дублируется ID"):
        service.load_dataset()
    payload = full_dataset()
    payload[1]["text"] = payload[0]["text"]
    write_dataset(tmp_path, payload)
    with pytest.raises(DatasetValidationError, match="повторяющийся"):
        service.load_dataset()


def test_too_few_records_and_bad_category(tmp_path) -> None:
    service, _, _, _ = _service(tmp_path, full_dataset()[:19])
    with pytest.raises(DatasetValidationError, match="ровно 30"):
        service.load_dataset()
    payload = full_dataset()
    payload[0]["category"] = "unknown"
    write_dataset(tmp_path, payload)
    with pytest.raises(DatasetValidationError, match="категор"):
        service.load_dataset()


def test_prepare_vectors_keeps_metadata(tmp_path) -> None:
    service, _, _, settings = _service(tmp_path)
    record = KnowledgeRecord("rag-001", "Текст", "rag", "avahrus_educational_dataset")
    prepared = service.prepare_vectors([record], [[0.3] * 1536])
    document = prepared[0].as_document()
    assert document["_id"] == "rag-001"
    assert document["text"] == "Текст"
    assert document["category"] == "rag"
    assert document["source"] == "avahrus_educational_dataset"
    assert document["embedding_model"] == settings.embedding_model
    assert document["embedding_provider"] == settings.embedding_provider
    assert len(document["values"]) == 1536


def test_reload_skips_unchanged_embeddings(tmp_path) -> None:
    service, embeddings, pinecone, settings = _service(tmp_path)
    records = json.loads((tmp_path / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
    pinecone.stored = {item["id"]: _stored(item, settings) for item in records}
    pinecone.inspection = NamespaceInspection(30, list(pinecone.stored), [], True)
    plan = service.plan_upload()
    assert plan.pending == []
    assert len(plan.unchanged_ids) == 30
    result = service.upload_dataset(plan, paid_confirmed=False, foreign_confirmed=True)
    assert embeddings.calls == []
    assert pinecone.upserted == []
    assert result.fully_confirmed is True
    assert result.skipped == 30


def test_changed_text_is_embedded_again(tmp_path) -> None:
    service, embeddings, pinecone, settings = _service(tmp_path)
    records = json.loads((tmp_path / "data" / "knowledge_base.json").read_text(encoding="utf-8"))
    stored = _stored(records[0], settings)
    pinecone.stored[records[0]["id"]] = StoredRecord(
        id=stored.id,
        text="старый текст",
        category=stored.category,
        source=stored.source,
        embedding_model=stored.embedding_model,
        embedding_provider=stored.embedding_provider,
        embedding_dimension=stored.embedding_dimension,
        project=stored.project,
    )
    plan = service.plan_upload()
    assert len(plan.pending) == 30
    result = service.upload_dataset(plan, paid_confirmed=True, foreign_confirmed=True)
    assert embeddings.calls
    assert result.embedded == 30
    assert result.confirmed == 30
    assert pinecone.upserted[0].text != "старый текст"


def test_partial_upload_is_visible(tmp_path) -> None:
    service, _, pinecone, _ = _service(tmp_path)
    pinecone.fail_sync.add("rag-001")
    plan = service.plan_upload()
    with pytest.raises(PartialUploadError, match="rag-001") as caught:
        service.upload_dataset(plan, paid_confirmed=True, foreign_confirmed=True)
    assert caught.value.processed == 30
    assert "rag-001" in caught.value.failed_ids
    assert caught.value.confirmed == 29


def test_foreign_namespace_requires_confirmation(tmp_path) -> None:
    service, embeddings, pinecone, _ = _service(tmp_path)
    pinecone.inspection = NamespaceInspection(1, ["alien"], ["alien"], True)
    plan = service.plan_upload()
    with pytest.raises(NamespaceConflictError, match="другого проекта"):
        service.upload_dataset(plan, paid_confirmed=True, foreign_confirmed=False)
    assert embeddings.calls == []


def test_unreadable_namespace_stops(tmp_path) -> None:
    service, _, pinecone, _ = _service(tmp_path)
    pinecone.inspection = NamespaceInspection(5, [], [], False)
    with pytest.raises(NamespaceConflictError, match="безопасно"):
        service.plan_upload()


def test_missing_file(tmp_path) -> None:
    settings = make_settings(tmp_path)
    service = DatasetService(settings, FakeEmbeddings(), FakePinecone())
    with pytest.raises(DatasetValidationError, match="не найден"):
        service.load_dataset()


def test_upload_plan_type_is_explicit(tmp_path) -> None:
    service, _, _, _ = _service(tmp_path)
    plan = service.plan_upload()
    assert isinstance(plan, UploadPlan)
    assert sum(plan.categories.values()) == 30
