"""Structured logging configuration with secret redaction."""

import logging
import re
import sys


class SecretRedactingFilter(logging.Filter):
    """Mask accidental API key patterns (e.g., Google AIza... keys) from log output."""

    _KEY_PATTERN = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|GEMINI_API_KEY\s*=\s*\S+)")

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self._KEY_PATTERN.sub("[REDACTED_SECRET]", record.msg)
        if record.args:
            redacted_args = []
            for arg in record.args if isinstance(record.args, tuple) else (record.args,):
                if isinstance(arg, str):
                    redacted_args.append(self._KEY_PATTERN.sub("[REDACTED_SECRET]", arg))
                else:
                    redacted_args.append(arg)
            record.args = tuple(redacted_args)
        return True


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root logger with consistent formatting and secret filtering."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(SecretRedactingFilter())

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Keep noisy third-party loggers under control
    logging.getLogger("uvicorn.access").setLevel(logging.INFO)
    logging.getLogger("pymongo").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    return logging.getLogger("drone_security_analyst")
