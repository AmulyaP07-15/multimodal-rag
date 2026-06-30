"""Structured JSON logging. One line per event, level via MMRAG_LOG env."""
import json
import logging
import os
import sys


class JsonFormatter(logging.Formatter):
    def format(self, record):
        out = {
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        for k, v in getattr(record, "extra_fields", {}).items():
            out[k] = v
        return json.dumps(out)


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(JsonFormatter())
        logger.addHandler(h)
        logger.setLevel(os.environ.get("MMRAG_LOG", "INFO").upper())
        logger.propagate = False
    return logger


def log(logger: logging.Logger, level: str, msg: str, **fields):
    """logger-with-structured-fields helper: log(lg, 'info', 'retrieved', k=8)."""
    logger.log(getattr(logging, level.upper()),
               msg, extra={"extra_fields": fields})
