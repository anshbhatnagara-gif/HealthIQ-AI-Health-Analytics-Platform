from django.contrib.auth import logout
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from allauth.account.models import EmailAddress

from analytics_engine.forms import AnalyticsDateRangeForm
from analytics_engine.services import (
    build_blood_glucose_chart,
    build_blood_pressure_chart,
    build_body_temperature_chart,
    build_heart_rate_chart,
    get_user_health_insights,
    get_user_health_trends,
)
from report_analyzer.models import HealthReport

from .forms import ProfileEditForm


def _dashboard_display_name(full_name):
    name_parts = full_name.split()
    if len(name_parts) > 1 and len(name_parts) % 2 == 0:
        midpoint = len(name_parts) // 2
        if name_parts[:midpoint] == name_parts[midpoint:]:
            return ' '.join(name_parts[:midpoint])
    return full_name


@login_required
def dashboard(request):
    filter_submitted = bool(request.GET)
    date_range_form = AnalyticsDateRangeForm(request.GET or None)
    filters_valid = not filter_submitted or date_range_form.is_valid()
    chart_sections = []
    total_records = 0

    if filters_valid:
        date_range = (
            dict(date_range_form.cleaned_data) if filter_submitted else {}
        )
        period = date_range.pop('period', 'month') or 'month'
        chart_definitions = (
            ('blood-pressure', 'Blood Pressure', build_blood_pressure_chart),
            ('heart-rate', 'Heart Rate', build_heart_rate_chart),
            ('blood-glucose', 'Blood Glucose', build_blood_glucose_chart),
            ('body-temperature', 'Body Temperature', build_body_temperature_chart),
        )
        for slug, title, build_chart in chart_definitions:
            payload = build_chart(request.user, **date_range)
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
            start_date=date_range.get('start_date'),
            end_date=date_range.get('end_date'),
        )
        health_trends = get_user_health_trends(
            request.user,
            start_date=date_range.get('start_date'),
            end_date=date_range.get('end_date'),
        )
        trend_cards = []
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
    else:
        health_insights = None
        health_trends = None
        trend_cards = []

    return render(
        request,
        'dashboard.html',
        {
            'display_name': _dashboard_display_name(request.user.full_name),
            'date_range_form': date_range_form,
            'filter_submitted': filter_submitted,
            'analytics_available': filters_valid,
            'chart_sections': chart_sections,
            'health_insights': health_insights,
            'health_trends': health_trends,
            'trend_cards': trend_cards,
            'total_records': total_records,
            'report_count': HealthReport.objects.filter(user=request.user).count(),
        },
    )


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
    email_address = (
        EmailAddress.objects.filter(user=request.user)
        .order_by('-primary', '-id')
        .first()
    )
    return render(
        request,
        'accounts/profile.html',
        {
            'profile_email': email_address.email if email_address else request.user.email,
            'email_verified': bool(email_address and email_address.verified),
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
    email_address = (
        EmailAddress.objects.filter(user=request.user)
        .order_by('-primary', '-id')
        .first()
    )
    return render(
        request,
        'accounts/account_settings.html',
        {
            'profile_email': email_address.email if email_address else request.user.email,
            'email_verified': bool(email_address and email_address.verified),
        },
    )
