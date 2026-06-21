"""Logging setup helpers."""

from __future__ import annotations

import json
import logging
import logging.config
from logging import LogRecord
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from quant_platform.config.models import LoggingConfig


class JsonFormatter(logging.Formatter):
    """Minimal JSON formatter for structured logs."""

    def format(self, record: LogRecord) -> str:
        """Format a log record as JSON."""

        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(config: LoggingConfig) -> None:
    """Configure application logging from a validated config model."""

    handlers: dict[str, dict[str, Any]] = {
        "console": {
            "class": "logging.StreamHandler",
            "level": config.level,
            "formatter": "default",
            "stream": "ext://sys.stdout",
        }
    }
    if config.file.enabled:
        log_path = Path(config.file.path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers["file"] = {
            "()": RotatingFileHandler,
            "filename": str(log_path),
            "maxBytes": config.file.max_bytes,
            "backupCount": config.file.backup_count,
            "encoding": "utf-8",
            "level": config.level,
            "formatter": "default",
        }

    formatter: dict[str, Any]
    if config.json_enabled:
        formatter = {
            "()": JsonFormatter,
            "datefmt": config.date_format,
        }
    else:
        formatter = {
            "format": config.format,
            "datefmt": config.date_format,
        }

    logging.config.dictConfig(
        {
            "version": config.version,
            "disable_existing_loggers": config.disable_existing_loggers,
            "formatters": {"default": formatter},
            "handlers": handlers,
            "root": {
                "level": config.level,
                "handlers": list(handlers),
            },
            "loggers": {
                name: {"level": level, "propagate": True}
                for name, level in config.loggers.items()
            },
        }
    )
