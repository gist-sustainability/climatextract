"""Unit tests for the filter of ``http_errors.log``: only 4xx/5xx responses
and climatextract warnings are kept, also when LiteLLM's redaction filter has
already formatted the httpx message and cleared ``record.args``."""
import logging

import pytest

from climatextract.console import _is_http_error_record

HTTPX_FORMAT = 'HTTP Request: %s %s "%s %d %s"'  # as in httpx._client


def httpx_record(status: int, reason: str, args_cleared: bool) -> logging.LogRecord:
    record = logging.LogRecord("httpx", logging.INFO, "_client.py", 1, HTTPX_FORMAT,
                               ("POST", "https://example/x", "HTTP/1.1", status, reason), None)
    if args_cleared:  # what litellm._logging.SecretRedactionFilter does
        record.msg, record.args = record.getMessage(), None
    return record


@pytest.mark.parametrize("args_cleared", [False, True])
@pytest.mark.parametrize("status, reason, kept", [
    (200, "OK", False),
    (429, "Too Many Requests", True),
    (500, "Internal Server Error", True),
])
def test_httpx_status_filter(status, reason, kept, args_cleared):
    assert _is_http_error_record(httpx_record(status, reason, args_cleared)) is kept


def test_unknown_httpx_message_is_kept():
    record = logging.LogRecord("httpx", logging.INFO, "_client.py", 1, "something else", None, None)
    assert _is_http_error_record(record) is True


def test_climatextract_warnings_only():
    def record(level):
        return logging.LogRecord("climatextract.pipeline", level, "pipeline.py", 1, "msg", None, None)
    assert _is_http_error_record(record(logging.WARNING)) is True
    assert _is_http_error_record(record(logging.INFO)) is False
