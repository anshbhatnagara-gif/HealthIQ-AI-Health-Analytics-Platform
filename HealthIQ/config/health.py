from django.db import DatabaseError, connection
from django.http import JsonResponse
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_safe


@never_cache
@require_safe
def health_check(request):
    try:
        with connection.cursor() as cursor:
            cursor.execute('SELECT 1')
            cursor.fetchone()
    except DatabaseError:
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
