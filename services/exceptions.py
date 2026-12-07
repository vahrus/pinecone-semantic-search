"""Исключения приложения AVAHRUS Semantic Search."""


class AppError(Exception):
    """Базовая ошибка приложения. Сообщение безопасно показывать пользователю."""


class ConfigurationError(AppError):
    """Конфигурация отсутствует или не проходит проверку."""


class PaidOperationNotAllowedError(AppError):
    """Платная операция заблокирована флагом или отклонена пользователем."""


class EmbeddingError(AppError):
    """Ошибка обращения к Embedding API или разбора его ответа."""


class EmbeddingValidationError(EmbeddingError):
    """Вектор или входной текст не прошли локальную проверку."""


class EmbeddingAuthError(EmbeddingError):
    """Ключ Embedding API отклонён. Повторный запрос не выполняется."""


class EmbeddingRateLimitError(EmbeddingError):
    """Провайдер ограничил частоту запросов."""


class EmbeddingQuotaError(EmbeddingError):
    """Недостаточный баланс или исчерпанная квота. Повторный запрос не выполняется."""


class EmbeddingTimeoutError(EmbeddingError):
    """Истёк таймаут обращения к Embedding API."""


class EmbeddingModelError(EmbeddingError):
    """Модель недоступна или отклонила запрос из-за конфигурации."""


class PineconeConnectionError(AppError):
    """Pinecone недоступен, либо ключ или сеть не позволяют выполнить запрос."""


class IndexConfigurationError(AppError):
    """Индекс отсутствует или его параметры несовместимы с проектом."""


class IndexNotReadyError(AppError):
    """Индекс не перешёл в состояние Ready за отведённое время."""


class NamespaceConflictError(AppError):
    """Namespace содержит данные, которые нельзя безопасно перезаписывать."""


class DatasetValidationError(AppError):
    """Набор данных не соответствует учебному формату."""


class PartialUploadError(AppError):
    """Загрузка выполнена частично. Успешные записи не скрываются."""

    def __init__(
        self,
        message: str,
        *,
        processed: int,
        confirmed: int,
        failed_ids: list[str],
    ) -> None:
        super().__init__(message)
        self.processed = processed
        self.confirmed = confirmed
        self.failed_ids = list(failed_ids)


class SearchError(AppError):
    """Поисковый запрос или параметры поиска некорректны, либо поиск невозможен."""


class QueryValidationError(AppError):
    """Файл контрольных запросов не проходит проверку."""


class ReportError(AppError):
    """Отчёт нельзя построить или сохранить."""
