"""Точка входа AVAHRUS Semantic Search."""

from __future__ import annotations

import logging

from rich.console import Console

from cli.menu import Application
from config import configure_logging, load_settings
from services.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def main() -> int:
    """Загрузить конфигурацию и открыть меню."""

    console = Console()
    settings = None
    config_error = None
    try:
        settings = load_settings()
    except ConfigurationError as exc:
        config_error = str(exc)
    configure_logging(settings)
    if config_error:
        logger.error("Конфигурация не загружена: %s", config_error)
    application = Application(settings, config_error=config_error, console=console)
    try:
        application.run()
    except KeyboardInterrupt:
        console.print("\n[cyan]Выход.[/cyan]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
