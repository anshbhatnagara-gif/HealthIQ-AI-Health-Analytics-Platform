from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import FileResponse, Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST, require_http_methods

from .forms import HealthReportUploadForm
from .models import HealthReport
from .services.pdf import PdfProcessingError, process_health_report


@login_required
@require_http_methods(['GET', 'POST'])
def report_upload(request):
    if request.method == 'POST':
        form = HealthReportUploadForm(request.POST, request.FILES)
        if form.is_valid():
            report = HealthReport.objects.create(
                user=request.user,
                file=form.cleaned_data['file'],
                original_filename=form.cleaned_data['original_filename'],
            )
            try:
                process_health_report(report)
            except PdfProcessingError as error:
                messages.error(request, str(error))
            else:
                messages.success(request, 'Your PDF report was uploaded and processed.')
            return redirect('report_analyzer:detail', pk=report.pk)
    else:
        form = HealthReportUploadForm()
    return render(request, 'report_analyzer/upload.html', {'form': form})


@login_required
def report_list(request):
    reports = HealthReport.objects.filter(user=request.user)
    return render(request, 'report_analyzer/list.html', {'reports': reports})


@login_required
def report_detail(request, pk):
    report = get_object_or_404(HealthReport, pk=pk, user=request.user)
    return render(request, 'report_analyzer/detail.html', {'report': report})


@login_required
@require_GET
def report_download(request, pk):
    report = get_object_or_404(HealthReport, pk=pk, user=request.user)
    try:
        report_file = report.file.open('rb')
    except FileNotFoundError as error:
        raise Http404('The report file is no longer available.') from error
    except OSError:
        messages.error(
            request,
            'The report file cannot be read right now. Please try again later.',
        )
        return redirect('report_analyzer:detail', pk=report.pk)

    response = FileResponse(
        report_file,
        as_attachment=True,
        filename=report.original_filename,
        content_type='application/pdf',
    )
    response['X-Content-Type-Options'] = 'nosniff'
    return response


@login_required
@require_POST
def report_delete(request, pk):
    report = get_object_or_404(HealthReport, pk=pk, user=request.user)
    if report.file:
        try:
            report.file.delete(save=False)
        except OSError:
            messages.error(
                request,
                'The report file could not be deleted. The report was not removed.',
            )
            return redirect('report_analyzer:detail', pk=report.pk)
    report.delete()
    messages.success(request, 'The report was deleted.')
    return redirect('report_analyzer:list')
