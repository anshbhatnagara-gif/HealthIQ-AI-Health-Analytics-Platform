from pathlib import PurePath

from django import forms
from django.core.exceptions import ValidationError
from django.utils.text import get_valid_filename

from .constants import MAX_PDF_SIZE_BYTES
from .services.pdf import PdfProcessingError, validate_pdf_content


def sanitize_original_filename(filename):
    basename = str(filename).replace('\\', '/').rsplit('/', 1)[-1]
    sanitized = get_valid_filename(basename).strip('.')
    if not sanitized:
        sanitized = 'health-report.pdf'
    if PurePath(sanitized).suffix.lower() != '.pdf':
        raise ValidationError('Upload a file with a .pdf extension.')
    if len(sanitized) > 255:
        stem = PurePath(sanitized).stem
        sanitized = f'{stem[:251]}.pdf'
    return sanitized


class HealthReportUploadForm(forms.Form):
    file = forms.FileField(
        label='PDF report',
        widget=forms.ClearableFileInput(attrs={'accept': '.pdf,application/pdf'}),
    )

    def clean_file(self):
        uploaded_file = self.cleaned_data['file']
        if uploaded_file.size == 0:
            raise ValidationError('The uploaded PDF is empty.')
        if uploaded_file.size > MAX_PDF_SIZE_BYTES:
            raise ValidationError('PDF reports must be 100 MB or smaller.')

        try:
            content = uploaded_file.read(MAX_PDF_SIZE_BYTES + 1)
        finally:
            uploaded_file.seek(0)

        if len(content) > MAX_PDF_SIZE_BYTES:
            raise ValidationError('PDF reports must be 100 MB or smaller.')

        try:
            original_filename = sanitize_original_filename(uploaded_file.name)
            validate_pdf_content(content)
        except PdfProcessingError as error:
            raise ValidationError(str(error)) from error
        except ValidationError:
            raise

        self.cleaned_data['original_filename'] = original_filename
        return uploaded_file
