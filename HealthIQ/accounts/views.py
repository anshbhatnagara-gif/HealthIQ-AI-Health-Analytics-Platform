from datetime import timedelta

from django.contrib.auth import logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.core.exceptions import ValidationError
from django.shortcuts import redirect, render
from django.utils import timezone
from django.views.decorators.http import require_GET, require_POST, require_http_methods

from allauth.account.models import EmailAddress

from analytics_engine.forms import AnalyticsDateRangeForm
from analytics_engine.services import (
    build_blood_glucose_chart,
    build_blood_pressure_chart,
    build_body_temperature_chart,
    build_heart_rate_chart,
    compare_date_ranges,
    compare_multiple_metrics,
    get_user_health_insights,
    get_user_health_trends,
    get_user_records_dataframe,
    get_user_records_dataframe_for_ranges,
)
from analytics_engine.services.charts import (
    _build_multi_metric_comparison_chart_from_data,
    _build_period_comparison_chart_from_data,
)
from analytics_engine.services.insights import (
    _previous_range,
    _validate_bucket_limit,
)
from ai_engine.services import build_personalized_insights
from ml_engine.services import get_user_ml_overview
from report_analyzer.models import HealthReport

from .forms import AccountDeletionForm, ProfileEditForm
from .services.data_lifecycle import (
    DataDeletionError,
    delete_user_account,
    personal_data_export_response,
)


def _dashboard_display_name(full_name):
    name_parts = full_name.split()
    if len(name_parts) > 1 and len(name_parts) % 2 == 0:
        midpoint = len(name_parts) // 2
        if name_parts[:midpoint] == name_parts[midpoint:]:
            return ' '.join(name_parts[:midpoint])
    return full_name


def _dashboard_prefetch_range(start_date, end_date):
    if start_date is not None and end_date is not None:
        previous_start, _ = _previous_range(start_date, end_date)
        return previous_start, end_date
    if start_date is not None:
        today = timezone.localdate()
        if start_date <= today:
            previous_start, _ = _previous_range(start_date, today)
            return previous_start, None
        return start_date, None
    return None, end_date


def _account_verification_context(user):
    """Return owner email verification state without inventing status if missing."""
    email_address = (
        EmailAddress.objects.filter(user=user)
        .order_by('-primary', '-id')
        .first()
    )
    if email_address is None:
        return {
            'profile_email': user.email,
            'email_verified': None,
            'account_status_label': 'Unavailable',
        }
    verified = bool(email_address.verified)
    return {
        'profile_email': email_address.email,
        'email_verified': verified,
        'account_status_label': 'Verified' if verified else 'Verification pending',
    }


@login_required
def dashboard(request):
    filter_submitted = bool(request.GET)
    date_range_form = AnalyticsDateRangeForm(request.GET or None)
    filters_valid = not filter_submitted or date_range_form.is_valid()
    chart_sections = []
    total_records = 0
    health_insights = None
    health_trends = None
    trend_cards = []
    period_comparison = None
    period_comparison_plots = []
    multi_metric_comparison = None
    multi_metric_plot = None
    ml_overview = None
    personalized_insights = None

    today = timezone.localdate()
    date_presets = (
        {
            'label': 'Last 30 days',
            'period': 'week',
            'start_date': (today - timedelta(days=29)).isoformat(),
            'end_date': today.isoformat(),
        },
        {
            'label': 'Last 90 days',
            'period': 'month',
            'start_date': (today - timedelta(days=89)).isoformat(),
            'end_date': today.isoformat(),
        },
        {
            'label': 'Last 1 year',
            'period': 'month',
            'start_date': (today - timedelta(days=364)).isoformat(),
            'end_date': today.isoformat(),
        },
    )
    advanced_input_names = (
        'compare_a_start',
        'compare_a_end',
        'compare_b_start',
        'compare_b_end',
        'compare_metrics',
    )
    compare_mode_param = request.GET.get('compare_mode')
    advanced_panel_open = (
        any(request.GET.get(name) for name in advanced_input_names)
        or bool(compare_mode_param and compare_mode_param != 'dual_axis')
    )

    if filters_valid:
        cleaned = dict(date_range_form.cleaned_data) if filter_submitted else {}
        period = cleaned.get('period') or 'month'
        start_date = cleaned.get('start_date')
        end_date = cleaned.get('end_date')
        date_range = {
            'start_date': start_date,
            'end_date': end_date,
        }
        compare_a_start = cleaned.get('compare_a_start')
        compare_a_end = cleaned.get('compare_a_end')
        compare_b_start = cleaned.get('compare_b_start')
        compare_b_end = cleaned.get('compare_b_end')
        has_period_comparison = bool(
            compare_a_start and compare_a_end and compare_b_start and compare_b_end
        )
        selected_metrics = cleaned.get('compare_metrics') or []
        compare_mode = cleaned.get('compare_mode') or 'dual_axis'

        try:
            if start_date is not None and end_date is not None:
                _validate_bucket_limit(start_date, end_date, period)
            fetch_start, fetch_end = _dashboard_prefetch_range(start_date, end_date)
            if has_period_comparison:
                required_ranges = [
                    (fetch_start, fetch_end),
                    (compare_a_start, compare_a_end),
                    (compare_b_start, compare_b_end),
                ]
                shared_dataframe = get_user_records_dataframe_for_ranges(
                    request.user,
                    required_ranges,
                )
            else:
                shared_dataframe = get_user_records_dataframe(
                    request.user,
                    start_date=fetch_start,
                    end_date=fetch_end,
                )

            chart_definitions = (
                ('blood-pressure', 'Blood Pressure', build_blood_pressure_chart),
                ('heart-rate', 'Heart Rate', build_heart_rate_chart),
                ('blood-glucose', 'Blood Glucose', build_blood_glucose_chart),
                ('body-temperature', 'Body Temperature', build_body_temperature_chart),
            )
            for slug, title, build_chart in chart_definitions:
                payload = build_chart(
                    request.user,
                    dataframe=shared_dataframe,
                    **date_range,
                )
                total_records += payload['measurement_count']
                plots = [
                    {
                        'chart_id': f'analytics-chart-{slug}-{index}',
                        'data_id': f'analytics-chart-data-{slug}-{index}',
                        'payload': {
                            'data': chart['figure']['data'],
                            'layout': chart['figure']['layout'],
                            'config': chart['config'],
                        },
                        'unit': chart['unit'],
                    }
                    for index, chart in enumerate(payload['figures'])
                ]
                chart_sections.append(
                    {
                        'slug': slug,
                        'title': title,
                        'payload': payload,
                        'plots': plots,
                    }
                )
            health_insights = get_user_health_insights(
                request.user,
                period=period,
                start_date=start_date,
                end_date=end_date,
                dataframe=shared_dataframe,
            )
            health_trends = get_user_health_trends(
                request.user,
                start_date=start_date,
                end_date=end_date,
                dataframe=shared_dataframe,
            )
            direction_labels = {
                'increasing': 'Increasing',
                'decreasing': 'Decreasing',
                'stable': 'Stable',
                'insufficient_data': 'Insufficient data',
            }
            for metric in health_trends['metrics']:
                if metric['record_type'] == 'blood_pressure':
                    for comp_key, comp_title in (
                        ('systolic', 'Blood Pressure — Systolic'),
                        ('diastolic', 'Blood Pressure — Diastolic'),
                    ):
                        comp = metric['components'][comp_key]
                        trend_cards.append(
                            {
                                'title': comp_title,
                                'record_type': metric['record_type'],
                                'component': comp_key,
                                'unit': metric['unit'],
                                'direction': comp['direction'],
                                'direction_label': direction_labels[comp['direction']],
                                'measurement_count': comp['measurement_count'],
                                'data': comp,
                            }
                        )
                else:
                    comp = metric['components']['value']
                    trend_cards.append(
                        {
                            'title': metric['label'],
                            'record_type': metric['record_type'],
                            'component': 'value',
                            'unit': metric['unit'],
                            'direction': comp['direction'],
                            'direction_label': direction_labels[comp['direction']],
                            'measurement_count': comp['measurement_count'],
                            'data': comp,
                        }
                    )

            if has_period_comparison:
                period_comparison = compare_date_ranges(
                    request.user,
                    compare_a_start,
                    compare_a_end,
                    compare_b_start,
                    compare_b_end,
                    dataframe=shared_dataframe,
                )
                comparison_charts = _build_period_comparison_chart_from_data(
                    period_comparison
                )
                period_comparison_plots = [
                    {
                        'chart_id': f"period-comparison-chart-{index}",
                        'data_id': f"period-comparison-chart-data-{index}",
                        'label': chart['label'],
                        'unit': chart['unit'],
                        'payload': {
                            'data': chart['figure']['data'],
                            'layout': chart['figure']['layout'],
                            'config': chart['config'],
                        },
                    }
                    for index, chart in enumerate(comparison_charts['figures'])
                ]

            if selected_metrics:
                multi_metric_comparison = compare_multiple_metrics(
                    request.user,
                    selected_metrics,
                    start_date=start_date,
                    end_date=end_date,
                    mode=compare_mode,
                    dataframe=shared_dataframe,
                )
                mm_chart = _build_multi_metric_comparison_chart_from_data(
                    multi_metric_comparison
                )
                multi_metric_plot = {
                    'chart_id': 'multi-metric-comparison-chart',
                    'data_id': 'multi-metric-comparison-chart-data',
                    'axis_strategy': mm_chart['axis_strategy'],
                    'skipped_series': mm_chart['skipped_series'],
                    'payload': {
                        'data': mm_chart['figure']['data'],
                        'layout': mm_chart['figure']['layout'],
                        'config': mm_chart['config'],
                    },
                }
            ml_overview = get_user_ml_overview(
                request.user,
                dataframe=shared_dataframe,
            )
            personalized_insights = build_personalized_insights(
                request.user,
                start_date=start_date,
                end_date=end_date,
                period=period,
                dataframe=shared_dataframe,
                health_insights=health_insights,
                health_trends=health_trends,
                ml_overview=ml_overview,
            )
        except ValidationError as error:
            filters_valid = False
            chart_sections = []
            total_records = 0
            health_insights = None
            health_trends = None
            trend_cards = []
            period_comparison = None
            period_comparison_plots = []
            multi_metric_comparison = None
            multi_metric_plot = None
            ml_overview = None
            personalized_insights = None
            for message in error.messages:
                date_range_form.add_error(None, message)

    verification_context = _account_verification_context(request.user)
    response = render(
        request,
        'dashboard.html',
        {
            'display_name': _dashboard_display_name(request.user.full_name),
            'email_verified': verification_context['email_verified'],
            'account_status_label': verification_context['account_status_label'],
            'date_range_form': date_range_form,
            'date_presets': date_presets,
            'advanced_panel_open': advanced_panel_open,
            'filter_submitted': filter_submitted,
            'analytics_available': filters_valid,
            'chart_sections': chart_sections,
            'health_insights': health_insights,
            'health_trends': health_trends,
            'trend_cards': trend_cards,
            'period_comparison': period_comparison,
            'period_comparison_plots': period_comparison_plots,
            'multi_metric_comparison': multi_metric_comparison,
            'multi_metric_plot': multi_metric_plot,
            'ml_overview': ml_overview,
            'personalized_insights': personalized_insights,
            'total_records': total_records,
            'report_count': HealthReport.objects.filter(user=request.user).count(),
        },
    )
    response['Cache-Control'] = (
        'private, no-store, no-cache, max-age=0, must-revalidate'
    )
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    response['X-Content-Type-Options'] = 'nosniff'
    return response


@require_POST
def logout_view(request):
    logout(request)
    return redirect('login')


@login_required
@require_POST
def resend_verification(request):
    email_address = (
        EmailAddress.objects.filter(user=request.user, verified=False)
        .order_by('-primary', '-id')
        .first()
    )
    if email_address:
        email_address.send_confirmation(request, signup=True)
        messages.success(request, 'A new verification email has been sent.')
    else:
        messages.info(request, 'Your email address is already verified.')
    return redirect('account_email_verification_sent')


def verification_success(request):
    return render(request, 'accounts/verification_success.html')


@login_required
def profile(request):
    verification_context = _account_verification_context(request.user)
    return render(
        request,
        'accounts/profile.html',
        {
            'profile_email': verification_context['profile_email'],
            'email_verified': verification_context['email_verified'],
            'account_status_label': verification_context['account_status_label'],
        },
    )


@login_required
def edit_profile(request):
    if request.method == 'POST':
        form = ProfileEditForm(
            request.POST,
            request.FILES,
            instance=request.user,
        )
        if form.is_valid():
            old_photo = request.user.profile_photo
            updated_user = form.save()
            if (
                old_photo
                and updated_user.profile_photo
                and old_photo.name != updated_user.profile_photo.name
                and old_photo.storage
            ):
                old_photo.delete(save=False)
            messages.success(request, 'Your profile was updated.')
            return redirect('accounts:profile')
    else:
        form = ProfileEditForm(instance=request.user)

    return render(request, 'accounts/edit_profile.html', {'form': form})


@login_required
def account_settings(request):
    verification_context = _account_verification_context(request.user)
    return render(
        request,
        'accounts/account_settings.html',
        {
            'profile_email': verification_context['profile_email'],
            'email_verified': verification_context['email_verified'],
            'account_status_label': verification_context['account_status_label'],
        },
    )


@login_required
@require_GET
def export_personal_data(request):
    return personal_data_export_response(request.user)


@login_required
@require_http_methods(['GET', 'POST'])
def delete_account(request):
    form = AccountDeletionForm(
        request.POST if request.method == 'POST' else None,
    )
    if request.method == 'POST':
        if not form.is_valid():
            return render(
                request,
                'accounts/delete_account.html',
                {'form': form},
                status=400,
            )
        try:
            delete_user_account(request.user)
        except DataDeletionError:
            form.add_error(
                None,
                'We could not safely complete account deletion. '
                'Your account remains active; some files may already have '
                'been removed. Please retry or contact support.',
            )
            return render(
                request,
                'accounts/delete_account.html',
                {'form': form},
                status=503,
            )

        logout(request)
        return render(request, 'accounts/account_deleted.html')

    return render(
        request,
        'accounts/delete_account.html',
        {'form': form},
    )
