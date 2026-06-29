"""Unit tests for src.logger"""

import io
import json
import logging

from src.logger import ContextLogger, JSONFormatter, get_logger


class TestJSONFormatter:
    def test_formats_basic_record(self):
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="hello", args=(), exc_info=None,
        )
        formatted = JSONFormatter().format(record)
        data = json.loads(formatted)
        assert data["level"] == "INFO"
        assert data["message"] == "hello"
        assert data["logger"] == "test"
        assert "timestamp" in data

    def test_includes_context_when_set(self):
        record = logging.LogRecord(
            name="test", level=logging.INFO, pathname="", lineno=0,
            msg="hi", args=(), exc_info=None,
        )
        record.request_id = "req-1"
        record.image_id = "img-2"
        record.tenant_id = "tenant-3"
        data = json.loads(JSONFormatter().format(record))
        assert data["request_id"] == "req-1"
        assert data["image_id"] == "img-2"
        assert data["tenant_id"] == "tenant-3"


class TestGetLogger:
    def test_returns_configured_logger(self):
        logger = get_logger("test_logger", "DEBUG")
        assert logger.level == logging.DEBUG
        assert len(logger.handlers) == 1
        assert isinstance(logger.handlers[0].formatter, JSONFormatter)


class TestContextLogger:
    def test_context_propagation(self):
        buf = io.StringIO()
        logger = logging.getLogger("ctx-test")
        logger.handlers = []
        handler = logging.StreamHandler(buf)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)

        ctx = ContextLogger(logger)
        ctx.set_context(request_id="r1")
        ctx.info("hi")

        line = buf.getvalue().strip()
        data = json.loads(line)
        assert data["request_id"] == "r1"
        assert data["message"] == "hi"
