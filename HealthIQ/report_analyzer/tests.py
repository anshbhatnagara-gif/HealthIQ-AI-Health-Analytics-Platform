from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pymupdf
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase
from django.urls import reverse

from .constants import MAX_PDF_SIZE_BYTES
from .forms import HealthReportUploadForm
from .models import HealthReport
from .services.pdf import PdfResourceLimitError
from .services.pdf import (
    PdfProcessingError,
    extract_pdf_text,
    process_health_report,
)


class SizedPdfUpload(BytesIO):
    def __init__(self, name, content, reported_size):
        super().__init__(content)
        self.name = name
        self.size = reported_size
        self.content_type = 'application/pdf'


class HealthReportTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='report-owner@example.test',
            password='Report-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='report-other@example.test',
            password='Report-Test-Password-456!',
        )
        self.client.force_login(self.user)
        self.upload_url = reverse('report_analyzer:upload')
        self.list_url = reverse('report_analyzer:list')

    def tearDown(self):
        for report in HealthReport.objects.all():
            if report.file:
                report.file.delete(save=False)
        super().tearDown()

    @staticmethod
    def make_pdf(*page_texts):
        document = pymupdf.open()
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        content = document.tobytes()
        document.close()
        return content

    @staticmethod
    def make_encrypted_pdf():
        document = pymupdf.open()
        document.new_page()
        output = BytesIO()
        document.save(
            output,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw='synthetic-owner-password',
            user_pw='synthetic-user-password',
        )
        document.close()
        return output.getvalue()

    def upload(
        self,
        content=None,
        *,
        name='synthetic-report.pdf',
        content_type='application/pdf',
        extra=None,
    ):
        if content is None:
            content = self.make_pdf('Synthetic report text')
        data = {
            'file': SimpleUploadedFile(name, content, content_type),
        }
        data.update(extra or {})
        return self.client.post(self.upload_url, data)

    def create_report(self, *, user=None, content=None, name='synthetic-report.pdf'):
        if content is None:
            content = self.make_pdf('Synthetic report text')
        return HealthReport.objects.create(
            user=user or self.user,
            original_filename=name,
            file=SimpleUploadedFile(
                name,
                content,
                content_type='application/pdf',
            ),
        )

    def test_valid_pdf_upload_extracts_text_and_saves_privately(self):
        pdf_content = self.make_pdf('Synthetic page one', 'Synthetic page two')
        self.assertLess(len(pdf_content), MAX_PDF_SIZE_BYTES)
        response = self.upload(
            pdf_content,
            name='..\\private\\Synthetic report?.PDF',
            content_type='text/plain',
            extra={'user': self.other_user.pk},
        )

        report = HealthReport.objects.get(user=self.user)
        self.assertRedirects(
            response,
            reverse('report_analyzer:detail', kwargs={'pk': report.pk}),
        )
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(report.page_count, 2)
        self.assertIsNotNone(report.processed_at)
        self.assertEqual(
            report.extracted_text,
            'Synthetic page one\n\nSynthetic page two',
        )
        self.assertEqual(report.original_filename, 'Synthetic_report.PDF')
        self.assertNotIn('private', report.original_filename.lower())
        self.assertEqual(report.user, self.user)

        stored_path = Path(report.file.path).resolve()
        media_root = Path(settings.MEDIA_ROOT).resolve()
        self.assertNotIn(media_root, stored_path.parents)
        self.assertTrue(stored_path.exists())
        self.assertRegex(
            report.file.name,
            rf'^[0-9a-f]{{64}}/[0-9a-f]{{32}}\.pdf$',
        )
        with self.assertRaises(ValueError):
            _ = report.file.url

    def test_pdf_extraction_returns_text_and_page_count(self):
        extracted_text, page_count = extract_pdf_text(
            self.make_pdf('Synthetic first page', 'Synthetic second page')
        )

        self.assertEqual(page_count, 2)
        self.assertIn('Synthetic first page', extracted_text)
        self.assertIn('Synthetic second page', extracted_text)

    def test_upload_rejects_invalid_extension(self):
        response = self.upload(
            self.make_pdf('Synthetic report'),
            name='report.txt',
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '.pdf extension')
        self.assertFalse(HealthReport.objects.exists())

    def test_upload_rejects_invalid_pdf_content(self):
        response = self.upload(
            b'%PDF-1.7\nnot a real PDF document',
            name='malformed.pdf',
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'malformed or cannot be opened')
        self.assertFalse(HealthReport.objects.exists())

    def test_upload_rejects_missing_signature_even_with_pdf_mime_type(self):
        response = self.upload(b'plain text, not a PDF', name='not-a-pdf.pdf')

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'valid PDF signature')
        self.assertFalse(HealthReport.objects.exists())

    def test_upload_rejects_empty_file(self):
        response = self.upload(b'', name='empty.pdf')

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'file is empty')
        self.assertFalse(HealthReport.objects.exists())

    def test_upload_form_accepts_file_reported_at_exactly_one_hundred_megabytes(self):
        form = HealthReportUploadForm(
            files={
                'file': SizedPdfUpload(
                    'exact-limit.pdf',
                    self.make_pdf('Synthetic report'),
                    MAX_PDF_SIZE_BYTES,
                )
            }
        )

        self.assertTrue(form.is_valid(), form.errors)

    def test_upload_form_rejects_files_over_one_hundred_megabytes(self):
        form = HealthReportUploadForm(
            files={
                'file': SizedPdfUpload(
                    'oversized.pdf',
                    self.make_pdf('Synthetic report'),
                    MAX_PDF_SIZE_BYTES + 1,
                )
            }
        )

        self.assertFalse(form.is_valid())
        self.assertIn('100 MB or smaller', form.errors['file'][0])
        self.assertFalse(HealthReport.objects.exists())

    def test_upload_form_checks_actual_size_not_only_reported_size(self):
        content = self.make_pdf('Synthetic report that exceeds the test limit.')
        self.assertGreater(len(content), 100)
        uploaded_file = SizedPdfUpload(
            'misreported-size.pdf',
            content,
            reported_size=10,
        )

        with (
            patch('report_analyzer.forms.MAX_PDF_SIZE_BYTES', 100),
            patch('report_analyzer.services.pdf.MAX_PDF_SIZE_BYTES', 100),
        ):
            form = HealthReportUploadForm(files={'file': uploaded_file})
            form_is_valid = form.is_valid()

        self.assertFalse(form_is_valid)
        self.assertIn('100 MB or smaller', form.errors['file'][0])
        self.assertFalse(HealthReport.objects.exists())

    def test_upload_rejects_pdfs_over_page_limit(self):
        content = self.make_pdf('First page', 'Second page')
        with patch('report_analyzer.services.pdf.MAX_PDF_PAGE_COUNT', 1):
            response = self.upload(content, name='too-many-pages.pdf')

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '1 page or fewer')
        self.assertFalse(HealthReport.objects.exists())

    def test_extraction_rejects_text_over_limit_without_truncating(self):
        content = self.make_pdf('This extracted text is over the limit.')
        with patch(
            'report_analyzer.services.pdf.MAX_EXTRACTED_TEXT_CHARACTERS',
            10,
        ):
            with self.assertRaisesRegex(
                PdfResourceLimitError,
                'text was not truncated',
            ):
                extract_pdf_text(content)

    def test_upload_rejects_encrypted_pdf(self):
        response = self.upload(self.make_encrypted_pdf(), name='encrypted.pdf')

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Password-protected PDFs are not supported')
        self.assertFalse(HealthReport.objects.exists())

    def test_text_free_pdf_is_saved_as_failed_with_scanned_pdf_message(self):
        response = self.upload(self.make_pdf(''), name='scanned.pdf', extra=None)

        self.assertRedirects(
            response,
            reverse(
                'report_analyzer:detail',
                kwargs={'pk': HealthReport.objects.get().pk},
            ),
        )
        report = HealthReport.objects.get()
        self.assertEqual(report.status, HealthReport.Status.FAILED)
        self.assertEqual(report.extracted_text, '')
        self.assertIsNone(report.page_count)
        self.assertContains(
            self.client.get(
                reverse('report_analyzer:detail', kwargs={'pk': report.pk})
            ),
            'Scanned PDFs and PDFs without selectable text, malformed PDFs',
        )

    def test_processing_failure_marks_report_failed(self):
        report = self.create_report()

        with patch(
            'report_analyzer.services.pdf.extract_pdf_text',
            side_effect=PdfProcessingError('Synthetic parser failure.'),
        ):
            with self.assertRaises(PdfProcessingError):
                process_health_report(report)

        report.refresh_from_db()
        self.assertEqual(report.status, HealthReport.Status.FAILED)
        self.assertEqual(report.extracted_text, '')
        self.assertIsNone(report.page_count)
        self.assertIsNotNone(report.processed_at)

    def test_unexpected_processing_exception_marks_report_failed(self):
        report = self.create_report()

        with patch(
            'report_analyzer.services.pdf.extract_pdf_text',
            side_effect=RuntimeError('Sensitive parser details'),
        ):
            with self.assertRaises(PdfProcessingError) as raised:
                process_health_report(report)

        report.refresh_from_db()
        self.assertEqual(report.status, HealthReport.Status.FAILED)
        self.assertEqual(report.extracted_text, '')
        self.assertIsNone(report.page_count)
        self.assertIsNotNone(report.processed_at)
        self.assertNotIn('Sensitive parser details', str(raised.exception))
        self.assertIsInstance(raised.exception.__cause__, RuntimeError)

    def test_list_detail_and_download_are_scoped_to_report_owner(self):
        pdf_content = self.make_pdf('Synthetic report text')
        report = self.create_report(
            name='owner-report.pdf',
            content=pdf_content,
        )
        report.status = HealthReport.Status.PROCESSED
        report.extracted_text = 'Synthetic private report content'
        report.page_count = 1
        report.save(
            update_fields=('status', 'extracted_text', 'page_count')
        )

        list_response = self.client.get(self.list_url)
        detail_response = self.client.get(
            reverse('report_analyzer:detail', kwargs={'pk': report.pk})
        )
        download_response = self.client.get(
            reverse('report_analyzer:download', kwargs={'pk': report.pk})
        )
        self.assertContains(list_response, 'owner-report.pdf')
        self.assertContains(detail_response, 'Synthetic private report content')
        self.assertEqual(download_response.status_code, 200)
        self.assertEqual(download_response['Content-Type'], 'application/pdf')
        self.assertIn('attachment', download_response['Content-Disposition'])
        self.assertEqual(
            b''.join(download_response.streaming_content),
            pdf_content,
        )

        self.client.force_login(self.other_user)
        other_list_response = self.client.get(self.list_url)
        self.assertNotContains(other_list_response, 'owner-report.pdf')
        for name in ('detail', 'download', 'delete'):
            with self.subTest(endpoint=name):
                url = reverse(
                    f'report_analyzer:{name}',
                    kwargs={'pk': report.pk},
                )
                response = (
                    self.client.post(url)
                    if name == 'delete'
                    else self.client.get(url)
                )
                self.assertEqual(response.status_code, 404)

    def test_report_views_require_authentication(self):
        self.client.logout()
        paths = (
            self.upload_url,
            self.list_url,
            reverse('report_analyzer:detail', kwargs={'pk': 1}),
            reverse('report_analyzer:download', kwargs={'pk': 1}),
        )
        for path in paths:
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 302)

        delete_response = self.client.post(
            reverse('report_analyzer:delete', kwargs={'pk': 1})
        )
        self.assertEqual(delete_response.status_code, 302)

    def test_missing_report_file_returns_404(self):
        report = self.create_report()
        Path(report.file.path).unlink()

        response = self.client.get(
            reverse('report_analyzer:download', kwargs={'pk': report.pk})
        )

        self.assertEqual(response.status_code, 404)
        self.assertNotContains(response, 'private_report_uploads', status_code=404)

    def test_unreadable_report_file_shows_safe_message(self):
        report = self.create_report()
        detail_url = reverse(
            'report_analyzer:detail',
            kwargs={'pk': report.pk},
        )
        with patch(
            'report_analyzer.storage.PrivateReportStorage._open',
            side_effect=PermissionError('Sensitive filesystem path'),
        ):
            response = self.client.get(
                reverse('report_analyzer:download', kwargs={'pk': report.pk}),
                follow=True,
            )

        self.assertRedirects(response, detail_url)
        self.assertContains(response, 'cannot be read right now')
        self.assertNotContains(response, 'Sensitive filesystem path')

    def test_delete_is_post_only_and_removes_private_file(self):
        report = self.create_report()
        file_path = Path(report.file.path)
        self.assertTrue(file_path.exists())

        get_response = self.client.get(
            reverse('report_analyzer:delete', kwargs={'pk': report.pk})
        )
        self.assertEqual(get_response.status_code, 405)
        self.assertTrue(HealthReport.objects.filter(pk=report.pk).exists())
        self.assertTrue(file_path.exists())

        post_response = self.client.post(
            reverse('report_analyzer:delete', kwargs={'pk': report.pk})
        )
        self.assertRedirects(post_response, self.list_url)
        self.assertFalse(HealthReport.objects.filter(pk=report.pk).exists())
        self.assertFalse(file_path.exists())

    def test_delete_storage_error_preserves_report_row(self):
        report = self.create_report()
        detail_url = reverse(
            'report_analyzer:detail',
            kwargs={'pk': report.pk},
        )
        with patch(
            'report_analyzer.storage.PrivateReportStorage.delete',
            side_effect=PermissionError('Sensitive filesystem path'),
        ):
            response = self.client.post(
                reverse('report_analyzer:delete', kwargs={'pk': report.pk}),
                follow=True,
            )

        self.assertRedirects(response, detail_url)
        self.assertContains(response, 'report was not removed')
        self.assertTrue(HealthReport.objects.filter(pk=report.pk).exists())

    def test_report_delete_requires_csrf_token(self):
        report = self.create_report()
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.user)

        response = csrf_client.post(
            reverse('report_analyzer:delete', kwargs={'pk': report.pk})
        )

        self.assertEqual(response.status_code, 403)
        self.assertTrue(HealthReport.objects.filter(pk=report.pk).exists())

    def test_dashboard_links_to_reports_and_shows_owner_count(self):
        response = self.client.get(reverse('accounts:dashboard'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, reverse('report_analyzer:list'))
        self.assertContains(response, '<strong>0</strong>', html=True)
