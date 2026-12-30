import json
import logging
import re


_REDACTION_PATTERNS = (
    (re.compile(r'(?i)(bearer)\s+[A-Za-z0-9\-._~+/]+=*'), r'\1 [REDACTED]'),
    (re.compile(r'(?i)(postgres(?:ql)?://[^:\s/@]+):([^@\s/]+)@'), r'\1:[REDACTED]@'),
    (re.compile(r'(?i)(password|passwd|secret|token|authorization|api[_-]?key)\s*[:=]\s*[^\s,;]+'), r'\1=[REDACTED]'),
    (re.compile(r'(?i)(django_secret_key|email_host_password|django_db_password|pgpassword)\s*[:=]\s*[^\s,;]+'), r'\1=[REDACTED]'),
)


def redact_sensitive_text(text: str) -> str:
    """Redact common credential labels, bearer tokens, and DB URL passwords."""
    message = str(text)
    for pattern, replacement in _REDACTION_PATTERNS:
        message = pattern.sub(replacement, message)
    return message


class RedactingFilter(logging.Filter):
    """Redact common credential and secret labels from application log messages."""

    def filter(self, record):
        message = redact_sensitive_text(record.getMessage())
        record.msg = message
        record.args = ()
        return True


class JsonLogFormatter(logging.Formatter):
    """Minimal structured JSON log formatter without raw exception tracebacks."""

    def format(self, record):
        payload = {
            'level': record.levelname,
            'timestamp': self.formatTime(record, self.datefmt),
            'logger': record.name,
            'message': redact_sensitive_text(record.getMessage()),
        }
        return json.dumps(payload, ensure_ascii=True)
