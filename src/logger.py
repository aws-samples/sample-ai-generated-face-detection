"""Structured logging for the pipeline"""

import logging
import json
from typing import Any, Dict, Optional
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging"""

    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON"""
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        # Add context if available
        for field in ("request_id", "image_id", "tenant_id", "prompt_hash",
                      "violation_type", "error_code",
                      # Session_Check_Lambda fields (server-side-web-auth feature).
                      "source_ip", "username", "outcome", "duration_ms",
                      "event"):
            if hasattr(record, field):
                log_data[field] = getattr(record, field)

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_data)


def get_logger(name: str, log_level: str = "INFO") -> logging.Logger:
    """Get a configured logger instance"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level))

    # Remove existing handlers to avoid duplicates
    logger.handlers = []

    # Create console handler with JSON formatter
    handler = logging.StreamHandler()
    formatter = JSONFormatter()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


class ContextLogger:
    """Logger with context propagation.

    Uses a logging.Filter to inject context keys into each emitted LogRecord,
    so the JSONFormatter can surface them. Setting attributes on the logger
    itself (as an earlier version did) doesn't work because handlers see the
    LogRecord, not the logger.
    """

    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.context: Dict[str, Any] = {}
        self._filter = self._ContextFilter(self.context)
        # Attach the filter to every handler (and the logger itself)
        self.logger.addFilter(self._filter)

    class _ContextFilter(logging.Filter):
        def __init__(self, ctx: Dict[str, Any]):
            super().__init__()
            self._ctx = ctx

        def filter(self, record: logging.LogRecord) -> bool:
            for k, v in self._ctx.items():
                setattr(record, k, v)
            return True

    def set_context(self, **kwargs) -> None:
        """Set context variables"""
        self.context.update(kwargs)

    def clear_context(self) -> None:
        """Clear context variables"""
        self.context.clear()

    def _log(self, level: int, message: str, *args, **kwargs) -> None:
        self.logger.log(level, message, *args, **kwargs)

    def debug(self, message: str, *args, **kwargs) -> None:
        self._log(logging.DEBUG, message, *args, **kwargs)

    def info(self, message: str, *args, **kwargs) -> None:
        self._log(logging.INFO, message, *args, **kwargs)

    def warning(self, message: str, *args, **kwargs) -> None:
        self._log(logging.WARNING, message, *args, **kwargs)

    def error(self, message: str, *args, **kwargs) -> None:
        self._log(logging.ERROR, message, *args, **kwargs)

    def critical(self, message: str, *args, **kwargs) -> None:
        self._log(logging.CRITICAL, message, *args, **kwargs)
