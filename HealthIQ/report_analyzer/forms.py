from pathlib import PurePath

from django import forms
from django.core.exceptions import ValidationError

from .constants import (
    MAX_EXTRACTED_TEXT_CHARACTERS,
    MAX_PDF_SIZE_BYTES,
    SUPPORTED_FILE_ACCEPT,
)
from .services.validation import (
    ReportProcessingError,
    sanitize_original_filename,
    validate_report_upload,
)


class HealthReportUploadForm(forms.Form):
    file = forms.FileField(
        label='Medical report file',
        widget=forms.ClearableFileInput(attrs={'accept': SUPPORTED_FILE_ACCEPT}),
    )

    def clean_file(self):
        uploaded_file = self.cleaned_data['file']
        if uploaded_file.size == 0:
            raise ValidationError('The uploaded file is empty.')

        original_filename = sanitize_original_filename(uploaded_file.name)
        if (
            PurePath(original_filename).suffix.lower() == '.pdf'
            and uploaded_file.size > MAX_PDF_SIZE_BYTES
        ):
            raise ValidationError('PDF reports must be 100 MB or smaller.')

        try:
            validated = validate_report_upload(uploaded_file)
        except ReportProcessingError as error:
            raise ValidationError(str(error)) from error

        self.cleaned_data['original_filename'] = validated.original_filename
        self.cleaned_data['source_format'] = validated.source_format
        self.cleaned_data['content_type'] = validated.content_type
        return uploaded_file


class HealthReportReviewForm(forms.Form):
    reviewed_text = forms.CharField(
        label='Reviewed text for explanation',
        widget=forms.Textarea(attrs={'rows': 10}),
        strip=False,
    )

    def clean_reviewed_text(self):
        text = self.cleaned_data['reviewed_text'].replace('\x00', '')
        if len(text) > MAX_EXTRACTED_TEXT_CHARACTERS:
            raise ValidationError(
                'Reviewed text exceeds the '
                f'{MAX_EXTRACTED_TEXT_CHARACTERS:,}-character processing limit. '
                'The text was not truncated.'
            )
        if not text.strip():
            raise ValidationError('Reviewed text cannot be empty.')
        return text.strip()
