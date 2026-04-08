"""
Structured JSON logging for the Recipe MCP Server.

Every log line is a single JSON object — easy to parse by CloudWatch,
Datadog, or any log aggregator.

Usage:
    from log import get_logger
    logger = get_logger("my_module")
    logger.info("request", extra={"query": "...", "elapsed_ms": 120})
"""

import json
import logging


class _JsonFormatter(logging.Formatter):
    # Fields that are internal to LogRecord — never emitted as extra fields
    _SKIP = frozenset({
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName",
        "processName", "process", "message", "taskName",
    })

    def format(self, record: logging.LogRecord) -> str:
        obj: dict = {
            "time":   self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level":  record.levelname,
            "logger": record.name,
            "msg":    record.getMessage(),
        }
        if record.exc_info:
            obj["exc"] = self.formatException(record.exc_info)
        # Merge any extra={} fields passed by the caller
        for key, val in record.__dict__.items():
            if key not in self._SKIP:
                obj[key] = val
        return json.dumps(obj, ensure_ascii=False)


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes JSON lines to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
