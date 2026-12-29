import re


_REDACTION_PATTERNS = (
    re.compile(r'(?i)(password|passwd|secret|token|authorization|api[_-]?key)\s*[:=]\s*[^\s,;]+'),
    re.compile(r'(?i)(django_secret_key|email_host_password)\s*[:=]\s*[^\s,;]+'),
)


class RedactingFilter:
    """Redact common credential and secret labels from application log messages."""

    def filter(self, record):
        message = str(record.getMessage())
        for pattern in _REDACTION_PATTERNS:
            message = pattern.sub(r'\1=[REDACTED]', message)
        record.msg = message
        record.args = ()
        return True
