from datetime import date
from decimal import Decimal, InvalidOperation
import re

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import FileResponse, Http404
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST, require_http_methods

from ai_engine.services.report_explanations import (
    explain_report_text,
    report_explanation_fallback,
)

from .constants import MIME_TYPES_BY_FORMAT
from .forms import HealthReportReviewForm, HealthReportUploadForm
from .models import HealthReport
from .services.processor import process_health_report
from .services.table_extractor import extract_structured_lab_results
from .services.validation import ReportProcessingError

_ALLOWED_FLAGS = {'', 'H', 'L', 'HIGH', 'LOW', 'CRIT', 'CRITICAL', '*'}


def _private_no_store(response):
    response['Cache-Control'] = (
        'private, no-store, no-cache, max-age=0, must-revalidate'
    )
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    response['X-Content-Type-Options'] = 'nosniff'
    return response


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
                source_format=form.cleaned_data['source_format'],
                content_type=form.cleaned_data['content_type'],
            )
            try:
                process_health_report(report)
            except ReportProcessingError as error:
                messages.error(request, str(error))
            else:
                if report.ocr_used:
                    messages.success(
                        request,
                        'Your report was uploaded and processed using local OCR (RapidOCR). '
                        'Please verify extracted values against your original file.',
                    )
                else:
                    messages.success(
                        request,
                        'Your report was uploaded and processed.',
                    )
            return redirect('report_analyzer:detail', pk=report.pk)
    else:
        form = HealthReportUploadForm()
    return render(request, 'report_analyzer/upload.html', {'form': form})


@login_required
def report_list(request):
    reports = HealthReport.objects.filter(user=request.user)
    return _private_no_store(
        render(request, 'report_analyzer/list.html', {'reports': reports})
    )


def _status_display_label(status: str) -> str:
    return {
        'matched': 'Matched (verify visually)',
        'user_reviewed': 'User reviewed',
        'low_confidence': 'Manual review required (low OCR confidence)',
        'manual_review_required': 'Manual review required',
        'missing_value': 'Manual review required (missing value)',
        'missing_unit': 'Manual review required (missing unit)',
    }.get(status, 'Manual review required')


def _clean_structured_rows(raw_rows) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for row in raw_rows or ():
        if not isinstance(row, dict):
            continue
        test_name = str(row.get('test_name') or '').strip()
        value = row.get('value')
        unit = row.get('unit')
        ref_range = row.get('reference_range')
        if not test_name and not value and not unit and not ref_range:
            continue
        cleaned.append(row)
    return cleaned


def _build_detail_context(report: HealthReport, *, review_form=None) -> dict[str, object]:
    effective_text = report.effective_text
    raw_structured_rows = list(report.structured_results or [])
    if not raw_structured_rows and report.status == HealthReport.Status.PROCESSED and effective_text:
        raw_structured_rows = extract_structured_lab_results(
            effective_text,
            ocr_source=report.ocr_used,
        )

    structured_rows = _clean_structured_rows(raw_structured_rows)
    display_rows = []
    for index, row in enumerate(structured_rows):
        provenance = row.get('provenance')
        provenance = provenance if isinstance(provenance, dict) else {}
        source_format = str(provenance.get('format') or report.source_format)
        provenance_details = []
        if source_format == HealthReport.SourceFormat.PDF:
            if provenance.get('page_number') is not None:
                provenance_details.append(f"PDF page {provenance['page_number']}")
            if provenance.get('text_location'):
                provenance_details.append(str(provenance['text_location']))
        elif source_format in {
            HealthReport.SourceFormat.JPG,
            HealthReport.SourceFormat.PNG,
            HealthReport.SourceFormat.WEBP,
        }:
            provenance_details.append(str(provenance.get('source') or 'Image source unavailable'))
        elif source_format == HealthReport.SourceFormat.DOCX:
            if provenance.get('paragraph_index') is not None:
                provenance_details.append(
                    f"Paragraph {provenance['paragraph_index']}"
                )
            if provenance.get('table_index') is not None:
                table_parts = [f"Table {provenance['table_index']}"]
                if provenance.get('row_index') is not None:
                    table_parts.append(f"row {provenance['row_index']}")
                if provenance.get('column_indexes'):
                    table_parts.append(
                        'column(s) '
                        + ', '.join(str(value) for value in provenance['column_indexes'])
                    )
                provenance_details.append(', '.join(table_parts))
        elif source_format == HealthReport.SourceFormat.XLSX:
            if provenance.get('worksheet'):
                provenance_details.append(
                    f"Worksheet: {provenance['worksheet']}"
                )
            if provenance.get('cell_references'):
                provenance_details.append(
                    'Cell(s): '
                    + ', '.join(str(value) for value in provenance['cell_references'])
                )
            if provenance.get('row_index') is not None:
                provenance_details.append(f"Row {provenance['row_index']}")
        if not provenance_details:
            provenance_details = ['Unavailable provenance']
        display_rows.append(
            {
                **row,
                'test_name': row.get('test_name'),
                'value': row.get('value'),
                'unit': row.get('unit'),
                'reference_range': row.get('reference_range'),
                'flag': row.get('flag'),
                'report_date': row.get('report_date'),
                'confidence': row.get('confidence'),
                'uncertainty': row.get('uncertainty') or '',
                'duplicate_warning': row.get('duplicate_warning') or '',
                'conflict_warning': row.get('conflict_warning') or '',
                'index': index,
                'status_display': _status_display_label(str(row.get('review_status') or '')),
                'quality_display': str(
                    row.get('extraction_quality')
                    or ('HIGH' if row.get('confidence') is not None and float(row.get('confidence') or 0) >= 0.90
                        else 'MEDIUM' if row.get('confidence') is not None
                        else 'MANUAL REVIEW REQUIRED')
                ),
                'provenance_display': (
                    provenance.get('source')
                    if provenance.get('status') == 'Available'
                    else 'Unavailable provenance'
                ),
                'provenance_details': provenance_details,
            }
        )

    if report.status == HealthReport.Status.PROCESSED and (effective_text or structured_rows):
        explanation_result = explain_report_text(
            effective_text,
            ocr_used=report.ocr_used and not report.ocr_reviewed,
            structured_rows=structured_rows or None,
        )
    elif report.status == HealthReport.Status.FAILED:
        explanation_result = report_explanation_fallback('failed')
    elif report.status == HealthReport.Status.PROCESSED:
        explanation_result = report_explanation_fallback('no_text')
    else:
        explanation_result = report_explanation_fallback('not_ready')

    if review_form is None and report.status == HealthReport.Status.PROCESSED and effective_text:
        review_form = HealthReportReviewForm(initial={'reviewed_text': effective_text})

    return {
        'report': report,
        'explanation_result': explanation_result,
        'review_form': review_form,
        'structured_rows': display_rows,
        'ocr_status_label': report.ocr_status_label,
    }


@login_required
def report_detail(request, pk):
    report = get_object_or_404(HealthReport, pk=pk, user=request.user)
    return _private_no_store(
        render(
            request,
            'report_analyzer/detail.html',
            _build_detail_context(report),
        )
    )


@login_required
@require_POST
def report_review(request, pk):
    report = get_object_or_404(HealthReport, pk=pk, user=request.user)
    if report.status != HealthReport.Status.PROCESSED:
        messages.error(request, 'Only processed reports can be reviewed.')
        return redirect('report_analyzer:detail', pk=report.pk)

    form = HealthReportReviewForm(request.POST)
    if form.is_valid():
        reviewed_text = form.cleaned_data['reviewed_text']
        report.reviewed_text = reviewed_text
        report.ocr_reviewed = True
        rebuilt_rows = extract_structured_lab_results(
            reviewed_text,
            ocr_source=False,
        )
        existing_before_review = _clean_structured_rows(report.structured_results)
        for rebuilt_index, row in enumerate(rebuilt_rows):
            if rebuilt_index < len(existing_before_review):
                old = existing_before_review[rebuilt_index]
                row['provenance'] = old.get('provenance') or {
                    'status': 'Unavailable',
                    'source': 'Not provided',
                }
                row['original_value'] = old.get('original_value')
                row['original_unit'] = old.get('original_unit')
            if row.get('value') and row.get('unit') and row.get('review_status') == 'matched':
                row['review_status'] = 'user_reviewed'
                row['uncertainty'] = ''
        report.structured_results = rebuilt_rows
        report.save(update_fields=('reviewed_text', 'ocr_reviewed', 'structured_results'))
        messages.success(
            request,
            'Reviewed text saved. The original extracted text remains preserved for traceability.',
        )
        return redirect('report_analyzer:detail', pk=report.pk)

    return render(
        request,
        'report_analyzer/detail.html',
        _build_detail_context(report, review_form=form),
        status=400,
    )


@login_required
@require_POST
def report_review_results(request, pk):
    report = get_object_or_404(HealthReport, pk=pk, user=request.user)
    if report.status != HealthReport.Status.PROCESSED:
        messages.error(request, 'Only processed reports can be reviewed.')
        return redirect('report_analyzer:detail', pk=report.pk)

    raw_existing_rows = list(report.structured_results or [])
    if not raw_existing_rows and report.effective_text:
        raw_existing_rows = extract_structured_lab_results(
            report.effective_text,
            ocr_source=report.ocr_used,
        )
    existing_rows = _clean_structured_rows(raw_existing_rows)

    if not existing_rows:
        messages.error(request, 'No extracted table rows are available to review.')
        return redirect('report_analyzer:detail', pk=report.pk)

    updated_rows: list[dict[str, object]] = []
    for index, row in enumerate(existing_rows):
        test_name = str(request.POST.get(f'test_name_{index}', row.get('test_name') or '')).replace('\x00', '').strip()[:120]
        value = str(request.POST.get(f'value_{index}', row.get('value') or '')).replace('\x00', '').strip()[:40]
        unit = str(request.POST.get(f'unit_{index}', row.get('unit') or '')).replace('\x00', '').strip()[:32]
        ref_range = str(request.POST.get(f'reference_range_{index}', row.get('reference_range') or '')).replace('\x00', '').strip()[:64]
        report_date = str(request.POST.get(f'report_date_{index}', row.get('report_date') or '')).replace('\x00', '').strip()[:32]
        raw_flag = str(request.POST.get(f'flag_{index}', row.get('flag') or '')).strip().upper()
        flag = raw_flag if raw_flag in _ALLOWED_FLAGS else ''

        if not test_name:
            test_name = str(row.get('test_name') or '').strip()

        validation_warnings: list[str] = []
        if value:
            comparator_removed = re.sub(r'^(?:<=|>=|<|>|≤|≥)\s*', '', value)
            if ',' in comparator_removed:
                validation_warnings.append('Comma-formatted numeric values require correction.')
            else:
                try:
                    number = Decimal(comparator_removed)
                    if not number.is_finite() or abs(number) > Decimal('1000000000'):
                        validation_warnings.append('The result is outside the safe numeric range.')
                except InvalidOperation:
                    validation_warnings.append('The result is not a valid decimal number.')

        if report_date:
            try:
                date.fromisoformat(report_date)
            except ValueError:
                validation_warnings.append('Report date must use YYYY-MM-DD format.')
                report_date = ''

        if value and unit and not validation_warnings:
            review_status = 'user_reviewed'
            uncertainty = ''
        elif not value:
            review_status = 'missing_value'
            uncertainty = 'No result value was entered for this row.'
        elif not unit:
            review_status = 'missing_unit'
            uncertainty = 'No unit was entered for this reported value.'
        else:
            review_status = 'manual_review_required'
            uncertainty = ' '.join(validation_warnings)

        parts = [test_name, value, unit]
        if ref_range:
            parts.append(ref_range)
        if flag:
            parts.append(flag)
        reconstructed_line = '\t'.join(part for part in parts if part)

        updated_rows.append(
            {
                **row,
                'test_name': test_name,
                'value': value or None,
                'unit': unit or None,
                'reference_range': ref_range or None,
                'report_date': report_date or None,
                'flag': flag or None,
                'review_status': review_status,
                'uncertainty': uncertainty,
                'source_line': str(row.get('source_line') or reconstructed_line),
            }
        )

    report.structured_results = updated_rows
    report.reviewed_text = '\n'.join(
        '\t'.join(
            part
            for part in (
                row['test_name'],
                row['value'] or '',
                row['unit'] or '',
                row['reference_range'] or '',
                row['flag'] or '',
            )
            if part
        )
        for row in updated_rows
    )
    report.ocr_reviewed = True
    report.save(update_fields=('structured_results', 'reviewed_text', 'ocr_reviewed'))
    messages.success(
        request,
        'Structured results saved. The original OCR text remains preserved for traceability.',
    )
    return redirect('report_analyzer:detail', pk=report.pk)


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

    validated_content_type = MIME_TYPES_BY_FORMAT.get(
        report.source_format,
        'application/octet-stream',
    )
    response = FileResponse(
        report_file,
        as_attachment=True,
        filename=report.original_filename,
        content_type=validated_content_type,
    )
    return _private_no_store(response)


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
