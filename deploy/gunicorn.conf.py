"""Gunicorn production WSGI configuration for HealthIQ (Linux VPS, no Docker)."""

import os

bind = os.environ.get('GUNICORN_BIND', 'unix:/run/healthiq/gunicorn.sock')
workers = int(os.environ.get('GUNICORN_WORKERS', '3'))
worker_class = 'sync'
threads = int(os.environ.get('GUNICORN_THREADS', '2'))
timeout = int(os.environ.get('GUNICORN_TIMEOUT', '120'))
graceful_timeout = 30
keepalive = 5
max_requests = 1000
max_requests_jitter = 100

# Do not log query strings or personal health parameters.
accesslog = '-'
access_log_format = '%(h)s %(m)s %(U)s %(s)s %(b)s %(D)s'
errorlog = '-'
loglevel = os.environ.get('GUNICORN_LOG_LEVEL', 'info')

limit_request_line = 4094
limit_request_fields = 100
limit_request_field_size = 8190

preload_app = False
capture_output = True
