from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_http_methods

from ai_engine.services.health_values import explain_health_record

from .forms import HealthRecordForm
from .models import HealthRecord


@login_required
def health_record_list(request):
    records = (
        HealthRecord.objects.filter(user=request.user)
        .only(
            'pk',
            'record_type',
            'recorded_at',
            'systolic',
            'diastolic',
            'measurement_value',
            'unit',
        )
        .order_by('-recorded_at', '-created_at', '-pk')
    )
    paginator = Paginator(records, 25)
    page = paginator.get_page(request.GET.get('page'))
    return render(
        request,
        'health_records/health_records_list.html',
        {
            'records': page.object_list,
            'page_obj': page,
        },
    )


@login_required
def health_record_create(request):
    if request.method == 'POST':
        form = HealthRecordForm(request.POST)
        if form.is_valid():
            record = form.save(commit=False)
            record.user = request.user
            record.save()
            messages.success(request, 'Health record added.')
            return redirect('health_records:detail', pk=record.pk)
    else:
        form = HealthRecordForm()
    return render(
        request,
        'health_records/add_health_record.html',
        {'form': form, 'record': None},
    )


@login_required
def health_record_detail(request, pk):
    record = get_object_or_404(HealthRecord, pk=pk, user=request.user)
    return render(
        request,
        'health_records/health_record_detail.html',
        {
            'record': record,
            'explanation_result': explain_health_record(record),
        },
    )


@login_required
def health_record_update(request, pk):
    record = get_object_or_404(HealthRecord, pk=pk, user=request.user)
    if request.method == 'POST':
        form = HealthRecordForm(request.POST, instance=record)
        if form.is_valid():
            form.save()
            messages.success(request, 'Health record updated.')
            return redirect('health_records:detail', pk=record.pk)
    else:
        form = HealthRecordForm(instance=record)
    return render(
        request,
        'health_records/edit_health_record.html',
        {'form': form, 'record': record},
    )


@login_required
@require_http_methods(['GET', 'POST'])
def health_record_delete(request, pk):
    record = get_object_or_404(HealthRecord, pk=pk, user=request.user)
    if request.method == 'POST':
        record.delete()
        messages.success(request, 'Health record deleted.')
        return redirect('health_records:list')
    return render(request, 'health_records/delete_health_record.html', {'record': record})
