import logging

from django.conf import settings
from django.db import DatabaseError, connection
from django.http import JsonResponse
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_safe

from pathlib import Path

logger = logging.getLogger('HealthIQ.health')


def _check_database() -> bool:
    try:
        with connection.cursor() as cursor:
            cursor.execute('SELECT 1')
            cursor.fetchone()
        return True
    except DatabaseError:
        logger.warning('Health check database connectivity probe failed.')
        return False


def _check_storage_roots() -> bool:
    roots = (
        Path(getattr(settings, 'PRIVATE_REPORTS_ROOT', Path(settings.BASE_DIR) / 'private_report_uploads')),
        Path(getattr(settings, 'ML_MODELS_ROOT', Path(settings.BASE_DIR) / 'private_ml_models')),
    )
    for root in roots:
        try:
            if root.is_symlink():
                logger.warning('Health check rejected symlink storage root.')
                return False
            if root.exists() and not root.is_dir():
                logger.warning('Health check found non-directory storage root.')
                return False
        except OSError:
            logger.warning('Health check storage root inspection failed.')
            return False
    return True


@never_cache
@require_safe
def health_check(request):
    db_ok = _check_database()
    storage_ok = _check_storage_roots()
    if not (db_ok and storage_ok):
        return JsonResponse(
            {'status': 'degraded'},
            status=503,
            headers={'Cache-Control': 'no-store'},
        )
    return JsonResponse(
        {'status': 'ok'},
        status=200,
        headers={'Cache-Control': 'no-store'},
    )
