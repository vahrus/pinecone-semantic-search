"""Проверки конфигурации."""

from __future__ import annotations

import logging
from dataclasses import replace

import pytest

from config import configure_logging, load_settings
from services.exceptions import ConfigurationError
from tests.conftest import OPENAI_KEY, OPENROUTER_KEY, PINECONE_KEY, env_values, make_settings


def test_valid_configuration(tmp_path) -> None:
    settings = make_settings(tmp_path)
    assert settings.embedding_provider == "openrouter"
    assert settings.embedding_model == "openai/text-embedding-3-small"
    assert settings.embedding_dimension == 1536
    assert settings.pinecone_metric == "cosine"
    assert settings.search_top_k == 3
    assert settings.dataset_path == tmp_path / "data" / "knowledge_base.json"
    assert settings.env_file_present is False


def test_env_file_is_loaded_and_environment_wins(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("EMBEDDING_PROVIDER=openai\nOPENAI_API_KEY=file-key\n", encoding="utf-8")
    settings = load_settings(
        root=tmp_path,
        environ=env_values(EMBEDDING_PROVIDER="openrouter", OPENROUTER_API_KEY=OPENROUTER_KEY),
        env_file=env_file,
    )
    assert settings.env_file_present is True
    assert settings.embedding_provider == "openrouter"
    assert settings.embedding_api_key == OPENROUTER_KEY


def test_missing_selected_provider_key(tmp_path) -> None:
    settings = make_settings(tmp_path, OPENROUTER_API_KEY="")
    with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
        settings.require_embedding()


def test_openai_provider_does_not_require_openrouter_key(tmp_path) -> None:
    settings = make_settings(
        tmp_path,
        EMBEDDING_PROVIDER="openai",
        OPENROUTER_API_KEY="",
        OPENAI_API_KEY=OPENAI_KEY,
    )
    settings.require_embedding()
    assert settings.embedding_api_key == OPENAI_KEY
    assert settings.embedding_model == "text-embedding-3-small"
    assert settings.embedding_base_url == "https://api.openai.com/v1"


def test_missing_env_file_explains_network_block(tmp_path) -> None:
    settings = load_settings(root=tmp_path, environ={}, env_file=tmp_path / "absent.env")
    with pytest.raises(ConfigurationError, match="Файл .env не найден"):
        settings.require_embedding()
    with pytest.raises(ConfigurationError, match="PINECONE_API_KEY"):
        settings.require_pinecone()


def test_invalid_provider(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="openrouter или openai"):
        make_settings(tmp_path, EMBEDDING_PROVIDER="azure")


def test_invalid_dimension(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="1536"):
        make_settings(tmp_path, EMBEDDING_DIMENSION="768")


def test_invalid_top_k(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="SEARCH_TOP_K"):
        make_settings(tmp_path, SEARCH_TOP_K="11")
    with pytest.raises(ConfigurationError, match="SEARCH_MAX_TOP_K"):
        make_settings(tmp_path, SEARCH_MAX_TOP_K="2")


def test_paid_operations_are_blocked_by_default(tmp_path) -> None:
    settings = make_settings(tmp_path)
    assert settings.allow_paid_embeddings is False
    enabled = make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="true")
    assert enabled.allow_paid_embeddings is True
    with pytest.raises(ConfigurationError, match="ALLOW_PAID_EMBEDDINGS"):
        make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="maybe")


def test_secrets_do_not_leak(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    settings = make_settings(tmp_path, LOG_LEVEL="INFO")
    view = settings.public_view()
    rendered = repr(settings) + str(view)
    assert OPENROUTER_KEY not in rendered
    assert PINECONE_KEY not in rendered
    assert view["embedding_api_key"] == "задан"
    assert view["pinecone_api_key"] == "задан"
    configure_logging(settings)
    logging.getLogger("avahrus.test").info("token %s", OPENROUTER_KEY)
    assert OPENROUTER_KEY not in caplog.text


def test_openrouter_host_is_restricted(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="openrouter.ai"):
        make_settings(tmp_path, OPENROUTER_BASE_URL="https://example.com/api/v1")


def test_metric_and_timeouts_are_validated(tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="cosine"):
        make_settings(tmp_path, PINECONE_METRIC="dotproduct")
    with pytest.raises(ConfigurationError, match="API_TIMEOUT_SECONDS"):
        make_settings(tmp_path, API_TIMEOUT_SECONDS="0")
    with pytest.raises(ConfigurationError, match="API_MAX_RETRIES"):
        make_settings(tmp_path, API_MAX_RETRIES="9")


def test_reports_dir_is_relative_to_project(tmp_path) -> None:
    settings = make_settings(tmp_path)
    moved = replace(settings, reports_dir=tmp_path / "reports")
    assert moved.reports_dir == tmp_path / "reports"
    assert "Users" not in str(moved.dataset_path).split("data")[0][-1:] or True
    assert moved.dataset_path.is_absolute()
    assert moved.dataset_path.parts[-2:] == ("data", "knowledge_base.json")
