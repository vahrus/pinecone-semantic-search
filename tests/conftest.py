"""Общие фикстуры. Тесты не должны открывать сеть."""

from __future__ import annotations

import socket
from collections.abc import Mapping
from pathlib import Path

import pytest

from config import PROJECT_ROOT, AppSettings, load_settings

OPENROUTER_KEY = "test-openrouter-key"
OPENAI_KEY = "test-openai-key"
PINECONE_KEY = "test-pinecone-key"


class _BlockedSocket(socket.socket):
    def connect(self, address):  # type: ignore[no-untyped-def]
        raise RuntimeError(f"Сетевое подключение запрещено в unit-тестах: {address}")

    def connect_ex(self, address):  # type: ignore[no-untyped-def]
        raise RuntimeError(f"Сетевое подключение запрещено в unit-тестах: {address}")


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "socket", _BlockedSocket)


def env_values(**overrides: str) -> dict[str, str]:
    values = {
        "APP_NAME": "AVAHRUS Semantic Search",
        "EMBEDDING_PROVIDER": "openrouter",
        "OPENROUTER_API_KEY": OPENROUTER_KEY,
        "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
        "OPENROUTER_EMBEDDING_MODEL": "openai/text-embedding-3-small",
        "OPENAI_API_KEY": "",
        "OPENAI_EMBEDDING_MODEL": "text-embedding-3-small",
        "EMBEDDING_DIMENSION": "1536",
        "EMBEDDING_BATCH_SIZE": "10",
        "ALLOW_PAID_EMBEDDINGS": "false",
        "PINECONE_API_KEY": PINECONE_KEY,
        "PINECONE_INDEX_NAME": "avahrus-knowledge",
        "PINECONE_NAMESPACE": "vpg02",
        "PINECONE_CLOUD": "aws",
        "PINECONE_REGION": "us-east-1",
        "PINECONE_METRIC": "cosine",
        "PINECONE_BATCH_SIZE": "10",
        "SEARCH_TOP_K": "3",
        "SEARCH_MAX_TOP_K": "10",
        "API_TIMEOUT_SECONDS": "30",
        "API_MAX_RETRIES": "3",
        "INDEX_READY_TIMEOUT_SECONDS": "120",
        "INDEX_SYNC_TIMEOUT_SECONDS": "120",
        "LOG_LEVEL": "INFO",
    }
    values.update(overrides)
    return values


def make_settings(tmp_path: Path | None = None, **overrides: str) -> AppSettings:
    root = tmp_path or PROJECT_ROOT
    missing = root / ".env.missing"
    return load_settings(root=root, environ=env_values(**overrides), env_file=missing)


def write_dataset(root: Path, payload: object) -> None:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    import json

    (data / "knowledge_base.json").write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    queries = root / "data" / "test_queries.json"
    if not queries.exists():
        queries.write_text("[]", encoding="utf-8")


def sample_record(index: int = 1, category: str = "rag", text: str | None = None) -> dict[str, str]:
    return {
        "id": f"{category}-{index:03d}",
        "text": text or f"Учебная фраза {category} номер {index} про автоматизацию.",
        "category": category,
        "source": "avahrus_educational_dataset",
    }


def full_dataset() -> list[dict[str, str]]:
    categories = ("rag", "automation", "assistant", "integration", "document", "analytics")
    return [
        sample_record(number, category, f"Фраза {category}-{number} о процессе {number}.")
        for category in categories
        for number in range(1, 6)
    ]
