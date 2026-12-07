"""Проверки EmbeddingClient без реальных запросов."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from services.embedding_client import EmbeddingClient
from services.exceptions import (
    EmbeddingAuthError,
    EmbeddingError,
    EmbeddingModelError,
    EmbeddingQuotaError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingValidationError,
    PaidOperationNotAllowedError,
)
from services.schemas import DEMO_TEXT
from tests.conftest import make_settings


class APITimeoutError(Exception):
    pass


class ResponseError(Exception):
    def __init__(self, message: str, status_code: int, body: object | None = None, retry_after: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.response = SimpleNamespace(headers={"retry-after": retry_after} if retry_after else {})


def _item(index: int, value: float = 0.2, size: int = 1536):
    return SimpleNamespace(index=index, embedding=[value + index] + [value] * (size - 1))


class FakeEmbeddingsAPI:
    def __init__(self, data=None, error: Exception | None = None, failures: int = 0):
        self.data = data
        self.error = error
        self.failures = failures
        self.calls = 0
        self.payloads = []
        self.model_calls = 0

    def create(self, **kwargs):
        self.calls += 1
        self.payloads.append(kwargs)
        if self.failures:
            self.failures -= 1
            raise self.error or APITimeoutError("timeout")
        if self.error is not None and not self.data:
            raise self.error
        return SimpleNamespace(data=self.data)

    def retrieve(self, model: str):
        self.model_calls += 1
        if self.error is not None and not self.data:
            raise self.error
        return SimpleNamespace(id=model)


class FakeClient:
    def __init__(self, api: FakeEmbeddingsAPI):
        self.embeddings = api
        self.models = api


def _client(tmp_path, api: FakeEmbeddingsAPI | None = None, **overrides: str) -> tuple[EmbeddingClient, FakeEmbeddingsAPI]:
    api = api or FakeEmbeddingsAPI(data=[_item(0)])
    options = {"ALLOW_PAID_EMBEDDINGS": "true", "API_MAX_RETRIES": "2"}
    options.update(overrides)
    settings = make_settings(tmp_path, **options)
    return EmbeddingClient(settings, FakeClient(api), sleeper=lambda _seconds: None), api


def test_model_info_uses_confirmed_openrouter_price(tmp_path) -> None:
    client, _ = _client(tmp_path)
    info = client.get_model_info()
    assert info.cost_status == "known_paid"
    assert info.price_per_million_tokens_usd == 0.02
    assert "openrouter.ai/openai/text-embedding-3-small" in info.source_url
    assert "не итоговая" in info.price_note or "не" in info.price_note


def test_unknown_model_is_not_treated_as_free(tmp_path) -> None:
    client, _ = _client(tmp_path, OPENROUTER_EMBEDDING_MODEL="custom/unknown-model")
    info = client.get_model_info()
    assert info.cost_status == "unknown"
    assert info.price_per_million_tokens_usd is None
    with pytest.raises(PaidOperationNotAllowedError):
        EmbeddingClient(
            make_settings(tmp_path, OPENROUTER_EMBEDDING_MODEL="custom/unknown-model"),
            FakeClient(FakeEmbeddingsAPI()),
        ).get_embedding("текст", paid_confirmed=True)


def test_get_embedding_and_batch_order(tmp_path) -> None:
    api = FakeEmbeddingsAPI(data=[_item(1, 0.3), _item(0, 0.1)])
    client, _ = _client(tmp_path, api)
    first, second = client.get_embeddings(["первый текст", "второй текст"], paid_confirmed=True)
    assert first[0] == pytest.approx(0.1)
    assert second[0] == pytest.approx(1.3)
    assert api.payloads[0]["model"] == "openai/text-embedding-3-small"
    assert api.payloads[0]["dimensions"] == 1536
    api.data = [_item(0)]
    single = client.get_embedding("одна фраза", paid_confirmed=True)
    assert len(single) == 1536


def test_empty_text_and_batch_size(tmp_path) -> None:
    client, api = _client(tmp_path)
    with pytest.raises(EmbeddingValidationError, match="Пустой"):
        client.get_embedding("   ", paid_confirmed=True)
    with pytest.raises(EmbeddingValidationError, match="EMBEDDING_BATCH_SIZE"):
        client.get_embeddings(["фраза"] * 11, paid_confirmed=True)
    assert api.calls == 0


def test_vector_validation_rejects_bad_vectors(tmp_path) -> None:
    client, _ = _client(tmp_path)
    with pytest.raises(EmbeddingValidationError, match="размерность"):
        client.validate_embedding([0.1, 0.2])
    with pytest.raises(EmbeddingValidationError, match="пустой"):
        client.validate_embedding([])
    with pytest.raises(EmbeddingValidationError, match="нулевой"):
        client.validate_embedding([0.0] * 1536)
    with pytest.raises(EmbeddingValidationError, match="NaN"):
        client.validate_embedding([math.nan] + [0.1] * 1535)
    with pytest.raises(EmbeddingValidationError, match="Infinity"):
        client.validate_embedding([math.inf] + [0.1] * 1535)
    api = FakeEmbeddingsAPI(data=[SimpleNamespace(index=0, embedding=[0.2] * 3)])
    client, _ = _client(tmp_path, api)
    with pytest.raises(EmbeddingValidationError, match="размерность"):
        client.get_embedding("фраза для проверки", paid_confirmed=True)


def test_response_count_mismatch(tmp_path) -> None:
    api = FakeEmbeddingsAPI(data=[_item(0)])
    client, _ = _client(tmp_path, api)
    with pytest.raises(EmbeddingValidationError, match="не совпадает"):
        client.get_embeddings(["одна", "вторая"], paid_confirmed=True)


def test_paid_flag_and_confirmation(tmp_path) -> None:
    api = FakeEmbeddingsAPI()
    blocked = EmbeddingClient(
        make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="false"),
        FakeClient(api),
    )
    with pytest.raises(PaidOperationNotAllowedError, match="ALLOW_PAID_EMBEDDINGS=false"):
        blocked.get_embedding("платный текст", paid_confirmed=True)
    allowed, api2 = _client(tmp_path)
    with pytest.raises(PaidOperationNotAllowedError, match="не подтверждена"):
        allowed.get_embedding("платный текст", paid_confirmed=False)
    assert api.calls == 0
    assert api2.calls == 0


def test_authorization_is_not_retried(tmp_path) -> None:
    api = FakeEmbeddingsAPI(data=None, error=ResponseError("invalid api key", 401))
    client, _ = _client(tmp_path, api)
    with pytest.raises(EmbeddingAuthError):
        client.get_embedding("фраза", paid_confirmed=True)
    assert api.calls == 1


def test_timeout_is_retried_with_limit(tmp_path) -> None:
    sleeps: list[float] = []
    api = FakeEmbeddingsAPI(data=None, error=APITimeoutError("timed out"), failures=5)
    settings = make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="true", API_MAX_RETRIES="2")
    client = EmbeddingClient(settings, FakeClient(api), sleeper=sleeps.append)
    with pytest.raises(EmbeddingTimeoutError):
        client.get_embedding("фраза", paid_confirmed=True)
    assert api.calls == 3
    assert len(sleeps) == 2


def test_rate_limit_retries_then_succeeds(tmp_path) -> None:
    sleeps: list[float] = []
    api = FakeEmbeddingsAPI(
        data=[_item(0)],
        error=ResponseError("rate limit", 429, retry_after="0.4"),
        failures=1,
    )
    settings = make_settings(tmp_path, ALLOW_PAID_EMBEDDINGS="true", API_MAX_RETRIES="2")
    client = EmbeddingClient(settings, FakeClient(api), sleeper=sleeps.append)
    vector = client.get_embedding("фраза после лимита", paid_confirmed=True)
    assert len(vector) == 1536
    assert sleeps == [0.5]
    assert api.calls == 2


def test_quota_is_not_retried(tmp_path) -> None:
    api = FakeEmbeddingsAPI(
        data=None,
        error=ResponseError("insufficient_quota", 429, body={"code": "insufficient_quota"}),
    )
    client, _ = _client(tmp_path, api)
    with pytest.raises(EmbeddingQuotaError):
        client.get_embedding("фраза", paid_confirmed=True)
    assert api.calls == 1


def test_connection_check_does_not_create_embedding(tmp_path) -> None:
    api = FakeEmbeddingsAPI()
    client, _ = _client(tmp_path, api)
    result = client.check_connection()
    assert result.ok is True
    assert result.embedding_request_performed is False
    assert result.model_visible is True
    assert api.calls == 0
    assert api.model_calls == 1


def test_missing_model_does_not_hide_auth_and_does_not_embed(tmp_path) -> None:
    api = FakeEmbeddingsAPI(data=None, error=ResponseError("model not found", 404))
    client, _ = _client(tmp_path, api)
    result = client.check_connection()
    assert result.model_visible is False
    assert result.embedding_request_performed is False
    assert api.calls == 0


def test_demo_preview_contains_ten_numbers(tmp_path) -> None:
    api = FakeEmbeddingsAPI(data=[_item(0, 0.25)])
    client, _ = _client(tmp_path, api)
    result = client.run_demo(paid_confirmed=True)
    assert result.text == DEMO_TEXT
    assert result.dimension == 1536
    assert len(result.preview) == 10
    assert result.valid is True
    assert api.payloads[0]["input"] == [DEMO_TEXT]


def test_sdk_disables_builtin_retries(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.models = SimpleNamespace(retrieve=lambda model: SimpleNamespace(id=model))

    monkeypatch.setattr("openai.OpenAI", FakeOpenAI)
    client = EmbeddingClient(make_settings(tmp_path))
    check = client.check_connection()
    assert check.ok is True
    assert captured["max_retries"] == 0
    assert captured["api_key"]
    assert "HTTP-Referer" in captured["default_headers"]


def test_server_error_becomes_embedding_error(tmp_path) -> None:
    api = FakeEmbeddingsAPI(data=None, error=ResponseError("bad gateway", 502))
    client, _ = _client(tmp_path, api, API_MAX_RETRIES="0")
    with pytest.raises(EmbeddingError):
        client.get_embedding("фраза", paid_confirmed=True)


def test_bad_request_is_model_error(tmp_path) -> None:
    api = FakeEmbeddingsAPI(data=None, error=ResponseError("bad request", 400))
    client, _ = _client(tmp_path, api)
    with pytest.raises(EmbeddingModelError):
        client.get_embedding("фраза", paid_confirmed=True)
    assert api.calls == 1
