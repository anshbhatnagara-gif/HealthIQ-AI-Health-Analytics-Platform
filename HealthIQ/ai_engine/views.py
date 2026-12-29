import hashlib
import logging

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST

from analytics_engine.services.records import get_user_records_dataframe

from .forms import InsightActionForm, InsightFilterForm
from .models import HealthInsightRecord
from .services import build_personalized_insights, sync_user_insights

logger = logging.getLogger('HealthIQ.ai_engine')


def _normalize_optional_text(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _build_evidence_context(evidence) -> dict:
    """Expose explicit optional evidence keys for templates without mutating stored JSON."""
    source = evidence if isinstance(evidence, dict) else {}
    return {
        'previous_baseline': source.get('previous_baseline'),
        'current_value': source.get('current_value'),
        'absolute_difference': source.get('absolute_difference'),
        'percentage_difference': source.get('percentage_difference'),
        'supporting_observations': source.get('supporting_observations'),
        'method': _normalize_optional_text(source.get('method')),
        'model_version': _normalize_optional_text(source.get('model_version')),
    }


def _extract_model_version(evidence) -> str | None:
    if not isinstance(evidence, dict):
        return None
    return _normalize_optional_text(evidence.get('model_version'))


def _private_no_store(response):
    response['Cache-Control'] = (
        'private, no-store, no-cache, max-age=0, must-revalidate'
    )
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    response['X-Content-Type-Options'] = 'nosniff'
    return response


@login_required
@require_GET
def insights_dashboard(request):
    filter_form = InsightFilterForm(request.GET)
    status_code = 200
    selected_metric = ''
    selected_category = ''
    selected_status = ''

    if filter_form.is_valid():
        selected_metric = filter_form.cleaned_data.get('metric_key') or ''
        selected_category = filter_form.cleaned_data.get('category') or ''
        selected_status = filter_form.cleaned_data.get('status') or ''
    elif request.GET:
        status_code = 400

    shared_df = get_user_records_dataframe(request.user)
    bundle = build_personalized_insights(request.user, dataframe=shared_df)
    if status_code == 200:
        sync_user_insights(request.user, bundle)

    history_qs = HealthInsightRecord.objects.filter(user=request.user)
    available_metrics = list(
        history_qs.order_by('metric_key')
        .values_list('metric_key', 'metric_label')
        .distinct()
    )

    if selected_metric:
        history_qs = history_qs.filter(metric_key=selected_metric)
    if selected_category:
        history_qs = history_qs.filter(category=selected_category)
    if selected_status:
        history_qs = history_qs.filter(status=selected_status)

    history_records = list(history_qs[:100])
    history_entries = [
        {
            'record': record,
            'evidence': _build_evidence_context(record.evidence),
            'model_version': _extract_model_version(record.evidence),
        }
        for record in history_records
    ]
    status_counts = {
        'active': HealthInsightRecord.objects.filter(
            user=request.user,
            status=HealthInsightRecord.Status.ACTIVE,
        ).count(),
        'reviewed': HealthInsightRecord.objects.filter(
            user=request.user,
            status=HealthInsightRecord.Status.REVIEWED,
        ).count(),
        'dismissed': HealthInsightRecord.objects.filter(
            user=request.user,
            status=HealthInsightRecord.Status.DISMISSED,
        ).count(),
    }

    response = render(
        request,
        'ai_engine/dashboard.html',
        {
            'insights_bundle': bundle,
            'history_records': history_records,
            'history_entries': history_entries,
            'status_counts': status_counts,
            'available_metrics': available_metrics,
            'filter_form': filter_form,
            'selected_metric': selected_metric,
            'selected_category': selected_category,
            'selected_status': selected_status,
        },
        status=status_code,
    )
    return _private_no_store(response)


@login_required
@require_POST
def insight_action(request, pk: int):
    record = get_object_or_404(HealthInsightRecord, pk=pk, user=request.user)
    form = InsightActionForm(request.POST)
    if not form.is_valid():
        return _private_no_store(
            JsonResponse({'status': 'invalid_request', 'errors': form.errors}, status=400)
        )

    action = form.cleaned_data['action']
    if action == 'review':
        record.status = HealthInsightRecord.Status.REVIEWED
        record.reviewed_at = timezone.now()
        record.save(update_fields=['status', 'reviewed_at'])
        messages.success(request, 'Insight marked as reviewed.')
    elif action == 'dismiss':
        record.status = HealthInsightRecord.Status.DISMISSED
        record.reviewed_at = timezone.now()
        record.save(update_fields=['status', 'reviewed_at'])
        messages.info(request, 'Insight dismissed from active view.')
    else:
        record.status = HealthInsightRecord.Status.ACTIVE
        record.reviewed_at = None
        record.save(update_fields=['status', 'reviewed_at'])
        messages.info(request, 'Insight reopened.')

    owner_hash = hashlib.sha256(str(request.user.pk).encode('utf-8')).hexdigest()[:12]
    logger.info(
        'Insight status updated owner=%s action=%s category=%s',
        owner_hash,
        action,
        record.category,
    )
    return redirect(reverse('ai_engine:dashboard'))


@login_required
@require_GET
def insights_json(request):
    filter_form = InsightFilterForm(request.GET)
    if not filter_form.is_valid():
        return _private_no_store(
            JsonResponse({'status': 'invalid_request', 'errors': filter_form.errors}, status=400)
        )

    selected_metric = filter_form.cleaned_data.get('metric_key') or ''
    selected_category = filter_form.cleaned_data.get('category') or ''

    shared_df = get_user_records_dataframe(request.user)
    bundle = build_personalized_insights(request.user, dataframe=shared_df)
    items = bundle['insights']
    if selected_metric:
        items = [item for item in items if item['metric_key'] == selected_metric]
    if selected_category:
        items = [item for item in items if item['category'] == selected_category]

    return _private_no_store(
        JsonResponse(
            {
                'status': 'ok',
                'generated_at': bundle['generated_at'],
                'total_count': len(items),
                'insights': items,
                'correlations': bundle['correlations'],
                'period_comparisons': bundle['period_comparisons'],
                'disclaimer': bundle['disclaimer'],
            },
            status=200,
        )
    )
