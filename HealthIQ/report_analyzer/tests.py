from datetime import timedelta
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import zipfile

import docx
import openpyxl
import pymupdf
from PIL import Image, ImageDraw, ImageFont
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.base import ContentFile
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.files.storage import FileSystemStorage
from django.core.management import CommandError, call_command
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from .constants import MAX_PDF_SIZE_BYTES
from .forms import HealthReportUploadForm
from .models import HealthReport
from .services.ocr import (
    OcrEmptyResultError,
    OcrResult,
    OcrLine,
    OcrTimeoutError,
    OcrUnavailableError,
    get_local_ocr_model_paths,
    is_ocr_available,
)
from .services.table_extractor import extract_structured_lab_results
from .services.pdf import (
    PdfProcessingError,
    PdfResourceLimitError,
    extract_pdf_text,
    process_health_report,
)
from .services.retention import cleanup_expired_reports
from .services.documents import extract_docx_content, extract_xlsx_content
from .services.processor import process_health_report as process_saved_report
from .storage import UnsafeStoragePath, delete_storage_file, resolve_storage_path


class SizedPdfUpload(BytesIO):
    def __init__(self, name, content, reported_size):
        super().__init__(content)
        self.name = name
        self.size = reported_size
        self.content_type = 'application/pdf'


class IsolatedPrivateReportStorageTestCase(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._private_storage = HealthReport._meta.get_field('file').storage
        cls._original_private_storage_location = cls._private_storage._location
        cls._private_storage_directory = TemporaryDirectory(
            prefix='healthiq-test-private-reports-',
        )
        cls.addClassCleanup(cls._private_storage_directory.cleanup)
        cls._private_storage._location = Path(cls._private_storage_directory.name)
        cls._private_storage.__dict__.pop('base_location', None)
        cls._private_storage.__dict__.pop('location', None)
        cls.addClassCleanup(cls._restore_private_storage_location)

    @classmethod
    def _restore_private_storage_location(cls):
        cls._private_storage._location = cls._original_private_storage_location
        cls._private_storage.__dict__.pop('base_location', None)
        cls._private_storage.__dict__.pop('location', None)


class HealthReportTests(IsolatedPrivateReportStorageTestCase):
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
        self.assertContains(response, 'supported extension')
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
        self.assertContains(response, 'file signature does not match')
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
        with patch('report_analyzer.services.ocr.is_ocr_available', return_value=False):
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
        self.assertEqual(report.ocr_status_label, 'OCR unavailable')
        self.assertContains(
            self.client.get(
                reverse('report_analyzer:detail', kwargs={'pk': report.pk})
            ),
            'Text extraction could not be completed.',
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
        for private_response in (
            list_response,
            detail_response,
            download_response,
        ):
            self.assertIn('no-store', private_response['Cache-Control'])
            self.assertIn('private', private_response['Cache-Control'])
            self.assertEqual(private_response['Pragma'], 'no-cache')
            self.assertEqual(private_response['X-Content-Type-Options'], 'nosniff')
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


class MultiFormatAndLocalOcrTests(IsolatedPrivateReportStorageTestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='multiformat-owner@example.test',
            password='Report-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='multiformat-other@example.test',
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
    def make_image_bytes(
        fmt='PNG',
        *,
        size=(120, 80),
        mode='RGB',
        color=(255, 255, 255),
        exif_orientation=None,
    ):
        image = Image.new(mode, size, color)
        draw = ImageDraw.Draw(image)
        draw.text((10, 10), 'HDL: 55 mg/dL', fill=(0, 0, 0) if mode != 'RGBA' else (0, 0, 0, 255))
        output = BytesIO()
        save_kwargs = {}
        if exif_orientation is not None:
            exif = Image.Exif()
            exif[0x0112] = exif_orientation
            save_kwargs['exif'] = exif.tobytes()
        image.save(output, format=fmt, **save_kwargs)
        image.close()
        return output.getvalue()

    @staticmethod
    def make_animated_webp_bytes():
        frame1 = Image.new('RGB', (64, 64), (255, 255, 255))
        frame2 = Image.new('RGB', (64, 64), (220, 220, 220))
        output = BytesIO()
        frame1.save(
            output,
            format='WEBP',
            save_all=True,
            append_images=[frame2],
            duration=100,
        )
        frame1.close()
        frame2.close()
        return output.getvalue()

    @staticmethod
    def make_scanned_pdf_bytes(*, pages=1):
        document = pymupdf.open()
        img_bytes = MultiFormatAndLocalOcrTests.make_image_bytes('PNG', size=(200, 100))
        for _ in range(pages):
            page = document.new_page()
            page.insert_image(pymupdf.Rect(50, 50, 250, 150), stream=img_bytes)
        content = document.tobytes()
        document.close()
        return content

    @staticmethod
    def make_hybrid_pdf_bytes():
        document = pymupdf.open()
        text_page = document.new_page()
        text_page.insert_text((72, 72), 'Blood glucose: 98 mg/dL')
        scanned_page = document.new_page()
        img_bytes = MultiFormatAndLocalOcrTests.make_image_bytes('PNG', size=(200, 100))
        scanned_page.insert_image(pymupdf.Rect(50, 50, 250, 150), stream=img_bytes)
        content = document.tobytes()
        document.close()
        return content

    @staticmethod
    def make_docx_bytes(paragraphs=(), tables=()):
        document = docx.Document()
        for text in paragraphs:
            document.add_paragraph(text)
        for rows in tables:
            table = document.add_table(rows=len(rows), cols=len(rows[0]))
            for row_idx, row_vals in enumerate(rows):
                for col_idx, val in enumerate(row_vals):
                    table.cell(row_idx, col_idx).text = val
        output = BytesIO()
        document.save(output)
        return output.getvalue()

    @staticmethod
    def make_xlsx_bytes(sheets):
        workbook = openpyxl.Workbook()
        first = True
        for title, rows in sheets.items():
            if first:
                ws = workbook.active
                ws.title = title
                first = False
            else:
                ws = workbook.create_sheet(title=title)
            for row in rows:
                ws.append(row)
        output = BytesIO()
        workbook.save(output)
        workbook.close()
        return output.getvalue()

    @staticmethod
    def make_zip_bytes(entries):
        output = BytesIO()
        with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, payload in entries.items():
                archive.writestr(name, payload)
        return output.getvalue()

    def upload(self, content, *, name, content_type='application/octet-stream'):
        return self.client.post(
            self.upload_url,
            {'file': SimpleUploadedFile(name, content, content_type)},
        )

    def test_supported_image_formats_ocr_and_private_downloads(self):
        cases = (
            ('scan.jpg', 'JPEG', 'RGB', None, 'jpg', 'image/jpeg', '.jpg'),
            ('scan.jpeg', 'JPEG', 'RGB', 6, 'jpg', 'image/jpeg', '.jpg'),
            ('scan.png', 'PNG', 'RGBA', None, 'png', 'image/png', '.png'),
            ('scan.webp', 'WEBP', 'RGB', None, 'webp', 'image/webp', '.webp'),
        )
        for filename, pil_fmt, mode, exif_orient, expected_fmt, expected_mime, expected_ext in cases:
            with self.subTest(filename=filename):
                raw = self.make_image_bytes(
                    pil_fmt,
                    mode=mode,
                    exif_orientation=exif_orient,
                )
                with (
                    patch('report_analyzer.services.ocr.is_ocr_available', return_value=True),
                    patch(
                        'report_analyzer.services.ocr._run_engine',
                        return_value=SimpleNamespace(txts=('HDL: 55 mg/dL',), scores=(0.98,)),
                    ) as mock_ocr,
                ):
                    response = self.upload(raw, name=filename, content_type='text/plain')

                report = HealthReport.objects.filter(original_filename=filename).first()
                self.assertIsNotNone(report)
                self.assertRedirects(
                    response,
                    reverse('report_analyzer:detail', kwargs={'pk': report.pk}),
                )
                self.assertEqual(report.status, HealthReport.Status.PROCESSED)
                self.assertEqual(report.source_format, expected_fmt)
                self.assertEqual(report.content_type, expected_mime)
                self.assertEqual(report.extraction_method, HealthReport.ExtractionMethod.IMAGE_OCR)
                self.assertTrue(report.ocr_used)
                self.assertIn('RapidOCR', report.ocr_warning)
                self.assertIn('misread digits', report.ocr_warning)
                self.assertEqual(report.ocr_status_label, 'OCR completed with warnings')
                self.assertEqual(report.extracted_text, 'HDL: 55 mg/dL')
                self.assertEqual(report.page_count, 1)
                self.assertTrue(report.file.name.endswith(expected_ext))
                if exif_orient == 6:
                    # 120x80 rotated 90 deg becomes 80x120 after EXIF transpose
                    passed_arr = mock_ocr.call_args.args[0]
                    self.assertEqual((passed_arr.shape[1], passed_arr.shape[0]), (80, 120))
                if mode == 'RGBA':
                    passed_arr = mock_ocr.call_args.args[0]
                    self.assertEqual(passed_arr.shape[2], 3)

                download_resp = self.client.get(
                    reverse('report_analyzer:download', kwargs={'pk': report.pk})
                )
                self.assertEqual(download_resp.status_code, 200)
                self.assertEqual(download_resp['Content-Type'], expected_mime)
                self.assertEqual(download_resp['X-Content-Type-Options'], 'nosniff')
                self.assertIn('attachment', download_resp['Content-Disposition'])
                self.assertEqual(b''.join(download_resp.streaming_content), raw)

    def test_docx_extracts_paragraphs_and_tables_with_explanation_integration(self):
        docx_bytes = self.make_docx_bytes(
            paragraphs=['Synthetic Lab Summary', 'Hemoglobin: 14.2 g/dL'],
            tables=[[['Analyte', 'Result', 'Unit'], ['LDL', '98', 'mg/dL']]],
        )
        response = self.upload(docx_bytes, name='lab-summary.docx')
        report = HealthReport.objects.get(original_filename='lab-summary.docx')
        self.assertRedirects(response, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(report.source_format, HealthReport.SourceFormat.DOCX)
        self.assertEqual(report.extraction_method, HealthReport.ExtractionMethod.DOCX_TEXT)
        self.assertFalse(report.ocr_used)
        self.assertIsNone(report.page_count)
        self.assertIn('Hemoglobin: 14.2 g/dL', report.extracted_text)
        self.assertIn('LDL\t98\tmg/dL', report.extracted_text)
        self.assertNotIn('|', report.extracted_text)
        self.assertTrue(report.file.name.endswith('.docx'))

        detail_response = self.client.get(
            reverse('report_analyzer:detail', kwargs={'pk': report.pk})
        )
        self.assertContains(detail_response, 'Word Document (DOCX)')
        self.assertContains(detail_response, 'LDL (low-density lipoprotein)')
        self.assertContains(detail_response, '98')
        self.assertNotContains(detail_response, 'OCR uncertainty notice')
        self.assertContains(detail_response, 'DOCX table')

    def test_xlsx_extracts_cached_values_without_evaluating_formulas(self):
        xlsx_bytes = self.make_xlsx_bytes(
            {
                'Lipids': [
                    ['Test', 'Value', 'Unit'],
                    ['HDL', 55, 'mg/dL'],
                    ['CalculatedRatio', '=B2/10', None],
                ]
            }
        )
        response = self.upload(xlsx_bytes, name='lipids.xlsx')
        report = HealthReport.objects.get(original_filename='lipids.xlsx')
        self.assertRedirects(response, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(report.source_format, HealthReport.SourceFormat.XLSX)
        self.assertEqual(report.extraction_method, HealthReport.ExtractionMethod.XLSX_CELLS)
        self.assertFalse(report.ocr_used)
        self.assertIn('HDL\t55\tmg/dL', report.extracted_text)
        self.assertNotIn('5.5', report.extracted_text)
        self.assertNotIn('=B2/10', report.extracted_text)
        self.assertNotIn('|', report.extracted_text)
        self.assertTrue(report.file.name.endswith('.xlsx'))

    def test_scanned_and_hybrid_pdfs_use_local_ocr(self):
        scanned_pdf = self.make_scanned_pdf_bytes(pages=1)
        with (
            patch('report_analyzer.services.ocr.is_ocr_available', return_value=True),
            patch(
                'report_analyzer.services.ocr._run_engine',
                return_value=SimpleNamespace(txts=('Triglycerides: 120 mg/dL',), scores=(0.95,)),
            ),
        ):
            self.upload(scanned_pdf, name='scanned-lab.pdf')

        scanned_report = HealthReport.objects.get(original_filename='scanned-lab.pdf')
        self.assertEqual(scanned_report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(scanned_report.extraction_method, HealthReport.ExtractionMethod.PDF_OCR)
        self.assertTrue(scanned_report.ocr_used)
        self.assertIn('page 1', scanned_report.ocr_warning)
        self.assertIn('Triglycerides: 120 mg/dL', scanned_report.extracted_text)

        hybrid_pdf = self.make_hybrid_pdf_bytes()
        with (
            patch('report_analyzer.services.ocr.is_ocr_available', return_value=True),
            patch(
                'report_analyzer.services.ocr._run_engine',
                return_value=SimpleNamespace(txts=('HDL: 55 mg/dL',), scores=(0.96,)),
            ),
        ):
            self.upload(hybrid_pdf, name='hybrid-lab.pdf')

        hybrid_report = HealthReport.objects.get(original_filename='hybrid-lab.pdf')
        self.assertEqual(hybrid_report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(hybrid_report.extraction_method, HealthReport.ExtractionMethod.PDF_HYBRID)
        self.assertTrue(hybrid_report.ocr_used)
        self.assertEqual(hybrid_report.page_count, 2)
        self.assertIn('page 2', hybrid_report.ocr_warning)
        self.assertIn('Blood glucose: 98 mg/dL', hybrid_report.extracted_text)
        self.assertIn('HDL: 55 mg/dL', hybrid_report.extracted_text)

    def test_missing_rapidocr_models_fail_safely_without_pretending_ocr_succeeded(self):
        png_bytes = self.make_image_bytes('PNG')
        with patch('report_analyzer.services.ocr.get_local_ocr_model_paths', return_value=None):
            response = self.upload(png_bytes, name='needs-ocr.png')

        report = HealthReport.objects.get(original_filename='needs-ocr.png')
        self.assertRedirects(response, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertEqual(report.status, HealthReport.Status.FAILED)
        self.assertEqual(report.ocr_status_label, 'OCR unavailable')
        self.assertEqual(report.extracted_text, '')
        self.assertFalse(report.ocr_used)

    def test_low_confidence_ocr_marks_manual_review_required_and_supports_correction(self):
        png_bytes = self.make_image_bytes('PNG')
        with (
            patch('report_analyzer.services.ocr.is_ocr_available', return_value=True),
            patch(
                'report_analyzer.services.ocr._run_engine',
                return_value=SimpleNamespace(txts=('HDL: 5S mg/dL',), scores=(0.62,)),
            ),
        ):
            self.upload(png_bytes, name='low-conf.png')

        report = HealthReport.objects.get(original_filename='low-conf.png')
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(report.ocr_status_label, 'Manual review required')
        self.assertIn('manual review is required', report.ocr_warning.lower())

        review_url = reverse('report_analyzer:review', kwargs={'pk': report.pk})
        # Other user cannot review or overwrite
        self.client.force_login(self.other_user)
        self.assertEqual(
            self.client.post(review_url, {'reviewed_text': 'HDL: 99 mg/dL'}).status_code,
            404,
        )

        # Owner saves corrected text; original extracted_text stays preserved
        self.client.force_login(self.user)
        resp = self.client.post(review_url, {'reviewed_text': 'HDL: 55 mg/dL'})
        self.assertRedirects(resp, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        report.refresh_from_db()
        self.assertTrue(report.ocr_reviewed)
        self.assertEqual(report.extracted_text, 'HDL: 5S mg/dL')
        self.assertEqual(report.reviewed_text, 'HDL: 55 mg/dL')
        self.assertEqual(report.ocr_status_label, 'OCR completed')

        detail_resp = self.client.get(reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertContains(detail_resp, 'HDL: 5S mg/dL')
        self.assertContains(detail_resp, 'HDL (high-density lipoprotein)')
        self.assertContains(detail_resp, '55')

    def test_ocr_timeout_marks_report_failed_safely(self):
        png_bytes = self.make_image_bytes('PNG')
        with (
            patch('report_analyzer.services.ocr.is_ocr_available', return_value=True),
            patch(
                'report_analyzer.services.ocr._run_engine',
                side_effect=RuntimeError('RapidOCR process timeout'),
            ),
        ):
            self.upload(png_bytes, name='timeout.png')

        report = HealthReport.objects.get(original_filename='timeout.png')
        self.assertEqual(report.status, HealthReport.Status.FAILED)
        self.assertEqual(report.ocr_status_label, 'OCR failed')
        self.assertEqual(report.extracted_text, '')

    def test_scanned_pdf_over_ocr_page_limit_fails_safely(self):
        scanned_pdf = self.make_scanned_pdf_bytes(pages=2)
        with (
            patch('report_analyzer.services.pdf.MAX_OCR_PAGE_COUNT', 1),
            patch('report_analyzer.services.ocr.is_ocr_available', return_value=True),
            patch(
                'report_analyzer.services.ocr._run_engine',
                return_value=SimpleNamespace(txts=('HDL: 55 mg/dL',), scores=(0.95,)),
            ),
        ):
            self.upload(scanned_pdf, name='too-many-ocr-pages.pdf')

        report = HealthReport.objects.get(original_filename='too-many-ocr-pages.pdf')
        self.assertEqual(report.status, HealthReport.Status.FAILED)

    def test_real_local_rapidocr_end_to_end_on_synthetic_image_and_pdf(self):
        """Real offline RapidOCR + ONNX Runtime test (no mocking)."""
        self.assertTrue(is_ocr_available())
        model_paths = get_local_ocr_model_paths()
        self.assertIsNotNone(model_paths)
        self.assertEqual(set(model_paths.keys()), {'det', 'cls', 'rec'})

        img = Image.new('RGB', (520, 140), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype('arial.ttf', 30)
        except OSError:
            font = ImageFont.load_default()
        draw.text((24, 48), 'HDL: 55 mg/dL', fill=(0, 0, 0), font=font)
        png_output = BytesIO()
        img.save(png_output, format='PNG')
        img.close()
        png_bytes = png_output.getvalue()

        response = self.upload(png_bytes, name='real-ocr-synthetic.png')
        report = HealthReport.objects.get(original_filename='real-ocr-synthetic.png')
        self.assertRedirects(response, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertTrue(report.ocr_used)
        self.assertEqual(report.extraction_method, HealthReport.ExtractionMethod.IMAGE_OCR)
        self.assertIn('HDL', report.extracted_text.upper())
        self.assertIn('55', report.extracted_text)

        # Also test a real scanned PDF through RapidOCR
        pdf_doc = pymupdf.open()
        pdf_page = pdf_doc.new_page(width=520, height=200)
        pdf_page.insert_image(pymupdf.Rect(10, 20, 510, 160), stream=png_bytes)
        scanned_pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        self.upload(scanned_pdf_bytes, name='real-scanned-synthetic.pdf')
        pdf_report = HealthReport.objects.get(original_filename='real-scanned-synthetic.pdf')
        self.assertEqual(pdf_report.status, HealthReport.Status.PROCESSED)
        self.assertTrue(pdf_report.ocr_used)
        self.assertEqual(pdf_report.extraction_method, HealthReport.ExtractionMethod.PDF_OCR)
        self.assertIn('HDL', pdf_report.extracted_text.upper())
        self.assertIn('55', pdf_report.extracted_text)

    def test_rejects_spoofed_extensions_macros_legacy_office_and_animated_webp(self):
        png_bytes = self.make_image_bytes('PNG')
        docm_like = self.make_zip_bytes(
            {
                '[Content_Types].xml': (
                    b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    b'<Override PartName="/word/document.xml" '
                    b'ContentType="application/vnd.ms-word.document.macroEnabled.main+xml"/>'
                    b'</Types>'
                ),
                'word/document.xml': b'<w:document/>',
                'word/vbaProject.bin': b'macro-payload',
            }
        )
        plain_zip = self.make_zip_bytes({'readme.txt': b'not ooxml'})
        legacy_ole = b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1' + b'\x00' * 64
        animated_webp = self.make_animated_webp_bytes()

        bad_uploads = (
            ('fake.pdf', png_bytes),
            ('script.exe', b'MZ\x90\x00'),
            ('legacy.doc', legacy_ole),
            ('legacy.xls', legacy_ole),
            ('macro.docm', docm_like),
            ('spoofed-macro.docx', docm_like),
            ('plain-zip.docx', plain_zip),
            ('animated.webp', animated_webp),
        )
        for filename, payload in bad_uploads:
            with self.subTest(filename=filename):
                resp = self.upload(payload, name=filename)
                self.assertEqual(resp.status_code, 200)
                self.assertFalse(HealthReport.objects.exists())

    def test_rejects_malformed_and_oversized_images_and_dimension_limits(self):
        self.assertEqual(self.upload(b'\xff\xd8\xffnotjpeg', name='broken.jpg').status_code, 200)
        self.assertEqual(self.upload(self.make_image_bytes('PNG', size=(8, 8)), name='tiny.png').status_code, 200)

        wide_png = self.make_image_bytes('PNG', size=(64, 64))
        with patch('report_analyzer.services.images.MAX_IMAGE_WIDTH', 32):
            resp = self.upload(wide_png, name='too-wide.png')
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, 'Image dimensions')

        with (
            patch('report_analyzer.services.validation._max_bytes_for_format', return_value=(100, '100 bytes')),
        ):
            oversized = self.make_image_bytes('PNG', size=(200, 200))
            resp = self.upload(oversized, name='oversized.png')
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, 'or smaller')
        self.assertFalse(HealthReport.objects.exists())

    def test_zip_bomb_and_xxe_and_xlsx_limits_are_blocked(self):
        bomb_docx = self.make_zip_bytes(
            {
                '[Content_Types].xml': (
                    b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    b'<Override PartName="/word/document.xml" '
                    b'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                    b'</Types>'
                ),
                'word/document.xml': b'A' * 500_000,
            }
        )
        with patch('report_analyzer.services.documents.MAX_ZIP_COMPRESSION_RATIO', 5):
            resp = self.upload(bomb_docx, name='bomb.docx')
            self.assertEqual(resp.status_code, 200)
            self.assertContains(resp, 'compression ratio')

        xxe_docx = self.make_zip_bytes(
            {
                '[Content_Types].xml': (
                    b'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                    b'<Override PartName="/word/document.xml" '
                    b'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                    b'</Types>'
                ),
                'word/document.xml': (
                    b'<?xml version="1.0"?>'
                    b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
                    b'<w:document><w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>'
                ),
            }
        )
        resp_xxe = self.upload(xxe_docx, name='xxe.docx')
        self.assertEqual(resp_xxe.status_code, 200)
        self.assertContains(resp_xxe, 'unsafe or malformed XML')

        xlsx_many_rows = self.make_xlsx_bytes(
            {'Sheet1': [['HDL', idx, 'mg/dL'] for idx in range(1, 6)]}
        )
        with patch('report_analyzer.services.documents.MAX_XLSX_ROWS_PER_SHEET', 2):
            self.upload(xlsx_many_rows, name='too-many-rows.xlsx')
        failed_xlsx = HealthReport.objects.get(original_filename='too-many-rows.xlsx')
        self.assertEqual(failed_xlsx.status, HealthReport.Status.FAILED)

    def test_cross_user_isolation_holds_for_non_pdf_reports(self):
        docx_bytes = self.make_docx_bytes(paragraphs=['HDL: 55 mg/dL'])
        self.upload(docx_bytes, name='owner-private.docx')
        report = HealthReport.objects.get(original_filename='owner-private.docx')

        self.client.force_login(self.other_user)
        for endpoint in ('detail', 'download', 'delete'):
            url = reverse(f'report_analyzer:{endpoint}', kwargs={'pk': report.pk})
            resp = self.client.post(url) if endpoint == 'delete' else self.client.get(url)
            self.assertEqual(resp.status_code, 404)


class MedicalTableExtractionTests(IsolatedPrivateReportStorageTestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='table-owner@example.test',
            password='Report-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='table-other@example.test',
            password='Report-Test-Password-456!',
        )
        self.client.force_login(self.user)
        self.upload_url = reverse('report_analyzer:upload')

    def tearDown(self):
        for report in HealthReport.objects.all():
            if report.file:
                report.file.delete(save=False)
        super().tearDown()

    @staticmethod
    def _box(x1, y1, x2, y2):
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    @staticmethod
    def _make_jpeg_bytes(width=900, height=280):
        img = Image.new('RGB', (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype('arial.ttf', 24)
        except OSError:
            font = ImageFont.load_default()
        draw.text((20, 20), 'Investigation', fill=(0, 0, 0), font=font)
        draw.text((310, 20), 'Result', fill=(0, 0, 0), font=font)
        draw.text((460, 20), 'Unit', fill=(0, 0, 0), font=font)
        draw.text((620, 20), 'Reference Range', fill=(0, 0, 0), font=font)

        draw.text((20, 90), 'Blood Glucose', fill=(0, 0, 0), font=font)
        draw.text((310, 90), '112.5', fill=(0, 0, 0), font=font)
        draw.text((460, 90), 'mg/dL', fill=(0, 0, 0), font=font)
        draw.text((620, 90), '70 - 110', fill=(0, 0, 0), font=font)

        draw.text((20, 160), 'Hemoglobin', fill=(0, 0, 0), font=font)
        draw.text((310, 160), '14.2', fill=(0, 0, 0), font=font)
        draw.text((460, 160), 'g/dL', fill=(0, 0, 0), font=font)
        draw.text((620, 160), '13.0 - 17.0', fill=(0, 0, 0), font=font)

        buf = BytesIO()
        img.save(buf, format='JPEG', quality=95)
        img.close()
        return buf.getvalue()

    def test_reconstructs_scrambled_ocr_reading_order_into_structured_rows(self):
        from .services.ocr import _extract_ocr_result
        from .services.table_extractor import extract_structured_lab_results

        # Intentionally scrambled column-first reading order
        scrambled = SimpleNamespace(
            txts=(
                '112.5',
                'Investigation',
                '70 - 110',
                'mg/dL',
                'Blood Glucose',
                'Result',
                'Unit',
                'Reference Range',
                'H',
                '14.2',
                'Hemoglobin',
                'g/dL',
                '13.0 - 17.0',
            ),
            scores=(0.97, 0.99, 0.95, 0.98, 0.99, 0.99, 0.99, 0.98, 0.94, 0.98, 0.99, 0.97, 0.95),
            boxes=(
                self._box(310, 90, 390, 118),
                self._box(20, 20, 180, 48),
                self._box(620, 90, 740, 118),
                self._box(460, 90, 540, 118),
                self._box(20, 90, 210, 118),
                self._box(310, 20, 390, 48),
                self._box(460, 20, 520, 48),
                self._box(620, 20, 810, 48),
                self._box(790, 90, 815, 118),
                self._box(310, 160, 370, 188),
                self._box(20, 160, 190, 188),
                self._box(460, 160, 530, 188),
                self._box(620, 160, 770, 188),
            ),
        )
        ocr_result = _extract_ocr_result(scrambled)
        self.assertIn('Blood Glucose\t112.5\tmg/dL\t70 - 110\tH', ocr_result.text)
        self.assertIn('Hemoglobin\t14.2\tg/dL\t13.0 - 17.0', ocr_result.text)
        self.assertNotEqual(ocr_result.raw_text, ocr_result.text)

        rows = extract_structured_lab_results(
            ocr_result.text,
            ocr_lines=ocr_result.lines,
            ocr_source=True,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['test_name'], 'Blood Glucose')
        self.assertEqual(rows[0]['value'], '112.5')
        self.assertEqual(rows[0]['unit'], 'mg/dL')
        self.assertEqual(rows[0]['reference_range'], '70 - 110')
        self.assertEqual(rows[0]['flag'], 'H')
        self.assertEqual(rows[0]['review_status'], 'matched')

        self.assertEqual(rows[1]['test_name'], 'Hemoglobin')
        self.assertEqual(rows[1]['value'], '14.2')
        self.assertEqual(rows[1]['unit'], 'g/dL')
        self.assertEqual(rows[1]['reference_range'], '13.0 - 17.0')
        self.assertIsNone(rows[1]['flag'])
        self.assertEqual(rows[1]['review_status'], 'matched')

    def test_inequality_missing_value_and_low_confidence_handling(self):
        from .services.ocr import OcrLine
        from .services.table_extractor import extract_structured_lab_results
        from ai_engine.services.report_explanations import explain_report_text

        lines = [
            OcrLine(
                text='Blood Glucose\t< 5.0\tmmol/L\t4.0 - 5.6',
                tokens=(),
                min_confidence=0.96,
                avg_confidence=0.96,
                low_confidence=False,
            ),
            OcrLine(
                text='LDL\tmg/dL\t< 100',
                tokens=(),
                min_confidence=0.95,
                avg_confidence=0.95,
                low_confidence=False,
            ),
            OcrLine(
                text='HDL\t55\tmg/dL\t> 40',
                tokens=(),
                min_confidence=0.61,
                avg_confidence=0.61,
                low_confidence=True,
            ),
        ]
        rows = extract_structured_lab_results('', ocr_lines=lines, ocr_source=True)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]['value'], '< 5.0')
        self.assertEqual(rows[0]['reference_range'], '4.0 - 5.6')
        self.assertEqual(rows[1]['value'], None)
        self.assertEqual(rows[1]['review_status'], 'missing_value')
        self.assertEqual(rows[2]['review_status'], 'low_confidence')

        explanation = explain_report_text('', ocr_used=True, structured_rows=rows)
        by_term = {entry.term.term: entry for entry in explanation.entries}
        # Low-confidence HDL must NOT be explained with a selected value
        self.assertEqual(by_term['HDL (high-density lipoprotein)'].status, 'ambiguous')
        self.assertIsNone(by_term['HDL (high-density lipoprotein)'].value_text)
        # Missing LDL value stays missing
        self.assertEqual(by_term['LDL (low-density lipoprotein)'].status, 'missing_value')
        self.assertIsNone(by_term['LDL (low-density lipoprotein)'].value_text)
        self.assertIn('not a diagnosis or treatment recommendation', explanation.disclaimer)

    def test_manual_review_results_preserves_original_ocr_and_enforces_owner_scope(self):
        from .services.ocr import OcrLine

        report = HealthReport.objects.create(
            user=self.user,
            original_filename='synthetic-table.jpg',
            source_format=HealthReport.SourceFormat.JPG,
            content_type='image/jpeg',
            status=HealthReport.Status.PROCESSED,
            extraction_method=HealthReport.ExtractionMethod.IMAGE_OCR,
            ocr_used=True,
            raw_ocr_text='5S\nHDL\nmg/dL',
            extracted_text='HDL\t5S\tmg/dL\t> 40',
            structured_results=[
                {
                    'test_name': 'HDL',
                    'value': '5S',
                    'unit': 'mg/dL',
                    'reference_range': '> 40',
                    'flag': None,
                    'confidence': 0.65,
                    'review_status': 'low_confidence',
                    'uncertainty': 'Low OCR confidence; verify manually.',
                    'source_line': 'HDL\t5S\tmg/dL\t> 40',
                    'ocr_source': True,
                }
            ],
        )

        # Confirm detail page renders table and hides uncertain value from explanation
        detail_url = reverse('report_analyzer:detail', kwargs={'pk': report.pk})
        before = self.client.get(detail_url)
        self.assertContains(before, 'Extracted Lab Results')
        self.assertContains(before, 'Manual review required (low OCR confidence)')
        self.assertIsNone(before.context['explanation_result'].entries[0].value_text)

        # Other user cannot update reviewed results
        review_results_url = reverse('report_analyzer:review_results', kwargs={'pk': report.pk})
        self.client.force_login(self.other_user)
        self.assertEqual(
            self.client.post(review_results_url, {'test_name_0': 'HDL', 'value_0': '99'}).status_code,
            404,
        )

        # Owner corrects value; original extracted_text & raw_ocr_text remain untouched
        self.client.force_login(self.user)
        resp = self.client.post(
            review_results_url,
            {
                'test_name_0': 'HDL',
                'value_0': '55',
                'unit_0': 'mg/dL',
                'reference_range_0': '> 40',
                'flag_0': '',
            },
        )
        self.assertRedirects(resp, detail_url)
        report.refresh_from_db()
        self.assertTrue(report.ocr_reviewed)
        self.assertEqual(report.raw_ocr_text, '5S\nHDL\nmg/dL')
        self.assertEqual(report.extracted_text, 'HDL\t5S\tmg/dL\t> 40')
        self.assertEqual(report.structured_results[0]['value'], '55')
        self.assertEqual(report.structured_results[0]['review_status'], 'user_reviewed')

        after = self.client.get(detail_url)
        self.assertEqual(after.context['explanation_result'].status, 'ready')
        self.assertEqual(after.context['explanation_result'].entries[0].value_text, '55')
        self.assertEqual(after.context['explanation_result'].entries[0].unit_text, 'mg/dL')
        self.assertContains(after, 'HDL\t5S\tmg/dL')

    def test_real_rapidocr_extracts_synthetic_multi_row_lab_table_jpeg(self):
        """Real unmocked RapidOCR + ONNX Runtime multi-row table JPEG test."""
        raw_jpeg = self._make_jpeg_bytes()
        resp = self.client.post(
            self.upload_url,
            {'file': SimpleUploadedFile('synthetic-lab-table.jpg', raw_jpeg, 'image/jpeg')},
        )
        report = HealthReport.objects.get(original_filename='synthetic-lab-table.jpg')
        self.assertRedirects(resp, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertTrue(report.ocr_used)
        self.assertTrue(bool(report.raw_ocr_text))
        self.assertTrue(len(report.structured_results) >= 2)

        by_value = {row['value']: row for row in report.structured_results if row.get('value')}
        self.assertIn('112.5', by_value)
        self.assertIn('14.2', by_value)
        self.assertIn('glucose', by_value['112.5']['test_name'].casefold())
        self.assertIn('hemoglobin', by_value['14.2']['test_name'].casefold())
        self.assertEqual(by_value['112.5']['unit'].casefold(), 'mg/dl')
        self.assertEqual(by_value['14.2']['unit'].casefold(), 'g/dl')

        detail_resp = self.client.get(reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertContains(detail_resp, 'Extracted Lab Results')
        self.assertContains(detail_resp, '112.5')
        self.assertContains(detail_resp, '14.2')
        self.assertContains(detail_resp, 'not a diagnosis or treatment recommendation')

    def test_four_row_synthetic_jpeg_end_to_end_and_explanation_matching(self):
        """Phase 6.4.2 regression: real RapidOCR on 4-row lab JPEG with misread unit & phrase range."""
        img = Image.new('RGB', (1000, 360), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype('arial.ttf', 22)
        except OSError:
            font = ImageFont.load_default()
        draw.text((20, 20), 'Test', fill=(0, 0, 0), font=font)
        draw.text((340, 20), 'Result', fill=(0, 0, 0), font=font)
        draw.text((480, 20), 'Unit', fill=(0, 0, 0), font=font)
        draw.text((640, 20), 'Reference Range', fill=(0, 0, 0), font=font)
        draw.text((880, 20), 'Flag', fill=(0, 0, 0), font=font)

        synthetic_rows = [
            ('Blood Glucose Fasting', '108.0', 'mg/dL', '70.0 - 100.0', 'H'),
            ('Blood Glucose PP (2 Hours)', '103.0', 'mg/dL', '70.0 - 140.0', ''),
            ('Hemoglobin', '13.8', 'g/dL', '12.0 - 16.0', ''),
            ('Total Cholesterol', '182.0', 'mg/dL', 'Less than 200', ''),
        ]
        for idx, (t, v, u, r, f) in enumerate(synthetic_rows):
            y = 80 + idx * 60
            draw.text((20, y), t, fill=(0, 0, 0), font=font)
            draw.text((340, y), v, fill=(0, 0, 0), font=font)
            draw.text((480, y), u, fill=(0, 0, 0), font=font)
            draw.text((640, y), r, fill=(0, 0, 0), font=font)
            if f:
                draw.text((880, y), f, fill=(0, 0, 0), font=font)

        buf = BytesIO()
        img.save(buf, format='JPEG', quality=95)
        img.close()
        raw_jpeg = buf.getvalue()

        resp = self.client.post(
            self.upload_url,
            {'file': SimpleUploadedFile('four-row-lab.jpg', raw_jpeg, 'image/jpeg')},
        )
        report = HealthReport.objects.get(original_filename='four-row-lab.jpg')
        self.assertRedirects(resp, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(len(report.structured_results), 4)

        by_name = {row['test_name']: row for row in report.structured_results}
        self.assertEqual(by_name['Blood Glucose Fasting']['value'], '108.0')
        self.assertEqual(by_name['Blood Glucose Fasting']['unit'], 'mg/dL')
        self.assertEqual(by_name['Blood Glucose Fasting']['reference_range'], '70.0 - 100.0')
        self.assertEqual(by_name['Blood Glucose Fasting']['flag'], 'H')
        self.assertEqual(by_name['Blood Glucose Fasting']['review_status'], 'matched')

        self.assertEqual(by_name['Blood Glucose PP (2 Hours)']['value'], '103.0')
        self.assertEqual(by_name['Blood Glucose PP (2 Hours)']['unit'], 'mg/dL')
        self.assertEqual(by_name['Blood Glucose PP (2 Hours)']['reference_range'], '70.0 - 140.0')
        self.assertEqual(by_name['Blood Glucose PP (2 Hours)']['review_status'], 'matched')

        self.assertEqual(by_name['Hemoglobin']['value'], '13.8')
        self.assertEqual(by_name['Hemoglobin']['reference_range'], '12.0 - 16.0')
        # If OCR misread g/dL (e.g. 7p/6), it MUST be preserved verbatim and flagged for manual review.
        if by_name['Hemoglobin']['unit'] != 'g/dL':
            self.assertEqual(by_name['Hemoglobin']['review_status'], 'manual_review_required')
            self.assertIn('manual review', by_name['Hemoglobin']['uncertainty'].lower())

        self.assertEqual(by_name['Total Cholesterol']['value'], '182.0')
        self.assertEqual(by_name['Total Cholesterol']['unit'], 'mg/dL')
        self.assertEqual(by_name['Total Cholesterol']['reference_range'], 'Less than 200')
        self.assertEqual(by_name['Total Cholesterol']['review_status'], 'matched')

        detail_resp = self.client.get(reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        entries = detail_resp.context['explanation_result'].entries
        explained_values = [
            (e.term.term, e.value_text, e.unit_text)
            for e in entries
            if e.status == 'explained'
        ]
        # Fasting & PP glucose must BOTH be explained separately (no false collision)
        self.assertIn(('Blood glucose', '108.0', 'mg/dL'), explained_values)
        self.assertIn(('Blood glucose', '103.0', 'mg/dL'), explained_values)
        self.assertIn(('Cholesterol', '182.0', 'mg/dL'), explained_values)
        # Detail HTML inputs must carry the extracted values
        self.assertContains(detail_resp, 'value="Blood Glucose Fasting"')
        self.assertContains(detail_resp, 'value="108.0"')
        self.assertContains(detail_resp, 'value="103.0"')
        self.assertContains(detail_resp, 'value="182.0"')
        self.assertContains(detail_resp, 'value="Less than 200"')

    def test_column_spacing_delimiters_and_duplicate_empty_row_filtering(self):
        from .services.table_extractor import extract_structured_lab_results

        variants = (
            (
                'Blood Glucose Fasting\t108.0\tmg/dL\t70.0 - 100.0\tH\n'
                'Blood Glucose Fasting\t108.0\tmg/dL\t70.0 - 100.0\tH\n'
                '\t\t\t\n'
                'Blood Glucose PP (2 Hours)\t103.0\tmg/dL\t70.0 - 140.0\n'
                'Hemoglobin\t13.8\t7p/6\t12.0 - 16.0\n'
                'Total Cholesterol\t182.0\tmg/dL\tLess than 200'
            ),
            (
                'Blood Glucose Fasting | 108.0 | mg/dL | 70.0 - 100.0 | H\n'
                'Blood Glucose PP (2 Hours) | 103.0 | mg/dL | 70.0 - 140.0\n'
                'Hemoglobin | 13.8 | 7p/6 | 12.0 - 16.0\n'
                'Total Cholesterol | 182.0 | mg/dL | Less than 200'
            ),
            (
                'Blood Glucose Fasting   108.0   mg/dL   70.0 - 100.0   H\n'
                'Blood Glucose PP (2 Hours)   103.0   mg/dL   70.0 - 140.0\n'
                'Hemoglobin   13.8   7p/6   12.0 - 16.0\n'
                'Total Cholesterol   182.0   mg/dL   Less than 200'
            ),
            (
                'Blood Glucose Fasting 108.0 mg/dL 70.0 - 100.0 H\n'
                'Blood Glucose PP (2 Hours) 103.0 mg/dL 70.0 - 140.0\n'
                'Hemoglobin 13.8 7p/6 12.0 - 16.0\n'
                'Total Cholesterol 182.0 mg/dL Less than 200'
            ),
        )
        for text in variants:
            with self.subTest(sample=text.splitlines()[0]):
                rows = extract_structured_lab_results(text, ocr_source=True)
                expected_count = 5 if text.count('Blood Glucose Fasting') == 2 else 4
                self.assertEqual(len(rows), expected_count)
                if expected_count == 5:
                    fasting_rows = [
                        row for row in rows
                        if row['test_name'] == 'Blood Glucose Fasting'
                    ]
                    self.assertEqual(len(fasting_rows), 2)
                    self.assertTrue(fasting_rows[1]['duplicate_warning'])
                by_name = {row['test_name']: row for row in rows}
                self.assertEqual(by_name['Blood Glucose Fasting']['value'], '108.0')
                self.assertEqual(by_name['Blood Glucose Fasting']['unit'], 'mg/dL')
                self.assertEqual(by_name['Blood Glucose PP (2 Hours)']['value'], '103.0')
                self.assertEqual(by_name['Hemoglobin']['value'], '13.8')
                self.assertEqual(by_name['Hemoglobin']['unit'], '7p/6')
                self.assertEqual(by_name['Hemoglobin']['review_status'], 'manual_review_required')
                self.assertEqual(by_name['Total Cholesterol']['value'], '182.0')
                self.assertEqual(by_name['Total Cholesterol']['reference_range'], 'Less than 200')
                self.assertEqual(by_name['Total Cholesterol']['review_status'], 'matched')

    def test_flabs_png_hba1c_and_estimated_average_glucose_end_to_end(self):
        """Test Case C regression: real RapidOCR PNG with HbA1C (%) and Estimated Average Glucose."""
        img = Image.new('RGB', (1000, 260), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype('arial.ttf', 22)
        except OSError:
            font = ImageFont.load_default()
        draw.text((20, 20), 'Test', fill=(0, 0, 0), font=font)
        draw.text((400, 20), 'Result', fill=(0, 0, 0), font=font)
        draw.text((540, 20), 'Unit', fill=(0, 0, 0), font=font)
        draw.text((700, 20), 'Reference Range', fill=(0, 0, 0), font=font)

        draw.text((20, 80), 'HbA1C', fill=(0, 0, 0), font=font)
        draw.text((400, 80), '5', fill=(0, 0, 0), font=font)
        draw.text((540, 80), '%', fill=(0, 0, 0), font=font)
        draw.text((700, 80), '4.0 - 6.0', fill=(0, 0, 0), font=font)

        draw.text((20, 140), 'Estimated Average Glucose', fill=(0, 0, 0), font=font)
        draw.text((400, 140), '96.80', fill=(0, 0, 0), font=font)
        draw.text((540, 140), 'mg/dL', fill=(0, 0, 0), font=font)
        draw.text((700, 140), '90 - 120', fill=(0, 0, 0), font=font)

        buf = BytesIO()
        img.save(buf, format='PNG')
        img.close()
        raw_png = buf.getvalue()

        resp = self.client.post(
            self.upload_url,
            {'file': SimpleUploadedFile('flabs-hba1c.png', raw_png, 'image/png')},
        )
        report = HealthReport.objects.get(original_filename='flabs-hba1c.png')
        self.assertRedirects(resp, reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertEqual(report.status, HealthReport.Status.PROCESSED)
        self.assertEqual(len(report.structured_results), 2)

        by_name = {row['test_name']: row for row in report.structured_results}
        self.assertEqual(by_name['HbA1C']['value'], '5')
        self.assertEqual(by_name['HbA1C']['unit'], '%')
        self.assertEqual(by_name['HbA1C']['reference_range'], '4.0 - 6.0')
        self.assertEqual(by_name['HbA1C']['review_status'], 'matched')

        self.assertEqual(by_name['Estimated Average Glucose']['value'], '96.80')
        self.assertEqual(by_name['Estimated Average Glucose']['unit'], 'mg/dL')
        self.assertEqual(by_name['Estimated Average Glucose']['reference_range'], '90 - 120')
        self.assertEqual(by_name['Estimated Average Glucose']['review_status'], 'matched')

        detail_resp = self.client.get(reverse('report_analyzer:detail', kwargs={'pk': report.pk}))
        self.assertContains(detail_resp, 'value="HbA1C"')
        self.assertContains(detail_resp, 'value="5"')
        self.assertContains(detail_resp, 'value="%"')
        self.assertContains(detail_resp, 'value="4.0 - 6.0"')
        self.assertContains(detail_resp, 'value="Estimated Average Glucose"')
        self.assertContains(detail_resp, 'value="96.80"')
        self.assertContains(detail_resp, 'value="mg/dL"')
        self.assertContains(detail_resp, 'value="90 - 120"')

        explanation = detail_resp.context['explanation_result']
        self.assertEqual(explanation.status, 'ready')
        explained_terms = {entry.term.term: (entry.value_text, entry.unit_text) for entry in explanation.entries}
        self.assertEqual(explained_terms['HbA1C (hemoglobin A1C)'], ('5', '%'))
        self.assertEqual(explained_terms['Estimated average glucose (eAG)'], ('96.80', 'mg/dL'))
        self.assertNotIn('Blood glucose', explained_terms)

    def test_percent_unit_and_numbered_rows_variants(self):
        from .services.table_extractor import extract_structured_lab_results

        variants = (
            '1. HbA1C | 5 | % | 4.0 - 6.0\n2. Estimated Average Glucose | 96.80 | mg/dL | 90 - 120',
            'HbA1C\t5%\t4.0 - 6.0 %\nEstimated Average Glucose\t96.80mg/dL\t90 - 120',
            'HbA1C 5% 4.0% - 6.0%\nEstimated Average Glucose 96.80 mg/dL 90 - 120',
        )
        for text in variants:
            with self.subTest(sample=text.splitlines()[0]):
                rows = extract_structured_lab_results(text, ocr_source=True)
                self.assertEqual(len(rows), 2)
                self.assertEqual(rows[0]['test_name'], 'HbA1C')
                self.assertEqual(rows[0]['value'], '5')
                self.assertEqual(rows[0]['unit'], '%')
                self.assertEqual(rows[0]['review_status'], 'matched')
                self.assertEqual(rows[1]['test_name'], 'Estimated Average Glucose')
                self.assertEqual(rows[1]['value'], '96.80')
                self.assertEqual(rows[1]['unit'], 'mg/dL')
                self.assertEqual(rows[1]['review_status'], 'matched')


@override_settings(REPORT_RETENTION_DAYS=30, ENVIRONMENT='production')
class ReportRetentionCommandTests(IsolatedPrivateReportStorageTestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            email='retention-owner@example.test',
            password='Retention-Test-Password-123!',
        )
        self.now = timezone.now()

    def create_report(self, *, status, age_days):
        report = HealthReport.objects.create(
            user=self.user,
            file=ContentFile(
                b'synthetic report fixture',
                name=f'retention-{status}-{age_days}.pdf',
            ),
            original_filename=f'retention-{status}-{age_days}.pdf',
            source_format=HealthReport.SourceFormat.PDF,
            status=status,
        )
        HealthReport.objects.filter(pk=report.pk).update(
            uploaded_at=self.now - timedelta(days=age_days),
        )
        report.refresh_from_db()
        return report

    def test_dry_run_identifies_expired_reports_without_deleting(self):
        expired = self.create_report(
            status=HealthReport.Status.PROCESSED,
            age_days=31,
        )
        file_path = Path(expired.file.path)
        output = StringIO()

        call_command('purge_expired_reports', dry_run=True, stdout=output)

        self.assertIn('Dry run: 1 expired reports are eligible', output.getvalue())
        self.assertTrue(HealthReport.objects.filter(pk=expired.pk).exists())
        self.assertTrue(file_path.exists())

    def test_confirmed_cleanup_removes_expired_and_preserves_ineligible_reports(self):
        expired = self.create_report(
            status=HealthReport.Status.FAILED,
            age_days=31,
        )
        recent = self.create_report(
            status=HealthReport.Status.PROCESSED,
            age_days=29,
        )
        processing = self.create_report(
            status=HealthReport.Status.PROCESSING,
            age_days=60,
        )
        expired_path = Path(expired.file.path)
        recent_path = Path(recent.file.path)
        processing_path = Path(processing.file.path)
        output = StringIO()

        call_command('purge_expired_reports', confirm=True, stdout=output)

        self.assertIn('Deleted 1 expired reports', output.getvalue())
        self.assertFalse(HealthReport.objects.filter(pk=expired.pk).exists())
        self.assertFalse(expired_path.exists())
        self.assertTrue(HealthReport.objects.filter(pk=recent.pk).exists())
        self.assertTrue(recent_path.exists())
        self.assertTrue(HealthReport.objects.filter(pk=processing.pk).exists())
        self.assertTrue(processing_path.exists())

    def test_missing_expired_file_still_removes_its_metadata(self):
        report = self.create_report(
            status=HealthReport.Status.PROCESSED,
            age_days=31,
        )
        Path(report.file.path).unlink()

        counts = cleanup_expired_reports(dry_run=False, now=self.now)

        self.assertEqual(counts, {'eligible': 1, 'deleted': 1, 'errors': 0})
        self.assertFalse(HealthReport.objects.filter(pk=report.pk).exists())

    def test_filesystem_failure_preserves_expired_record(self):
        report = self.create_report(
            status=HealthReport.Status.PROCESSED,
            age_days=31,
        )
        report.raw_ocr_text = 'Synthetic OCR text must never appear in cleanup output'
        report.save(update_fields=['raw_ocr_text'])
        file_path = Path(report.file.path)
        output = StringIO()
        with patch.object(
            report.file.storage,
            'delete',
            side_effect=PermissionError('Synthetic path must not be logged'),
        ):
            call_command(
                'purge_expired_reports',
                confirm=True,
                stdout=output,
                stderr=StringIO(),
            )

        self.assertIn('0 expired reports', output.getvalue())
        self.assertNotIn('Synthetic OCR text', output.getvalue())
        self.assertNotIn(str(file_path), output.getvalue())
        self.assertTrue(HealthReport.objects.filter(pk=report.pk).exists())
        self.assertTrue(file_path.exists())

    def test_path_traversal_is_rejected_and_outside_file_is_untouched(self):
        with TemporaryDirectory(prefix='healthiq-retention-path-test-') as sandbox:
            root = Path(sandbox) / 'private'
            root.mkdir()
            outside_file = Path(sandbox) / 'outside-marker.txt'
            outside_file.write_text('synthetic marker', encoding='utf-8')
            storage = FileSystemStorage(location=root)

            with self.assertRaises(UnsafeStoragePath):
                delete_storage_file(storage, '../outside-marker.txt')

            with self.assertRaises(UnsafeStoragePath):
                resolve_storage_path(storage, str(outside_file))

            self.assertEqual(
                outside_file.read_text(encoding='utf-8'),
                'synthetic marker',
            )

    def test_command_refuses_destructive_cleanup_outside_production(self):
        with override_settings(ENVIRONMENT='development'):
            with self.assertRaisesMessage(
                CommandError,
                'allowed only in production',
            ):
                call_command('purge_expired_reports', confirm=True)

    def test_invalid_report_path_is_not_deleted_or_reported_as_success(self):
        report = self.create_report(
            status=HealthReport.Status.PROCESSED,
            age_days=31,
        )
        HealthReport.objects.filter(pk=report.pk).update(file='../outside.txt')
        output = StringIO()

        call_command('purge_expired_reports', dry_run=True, stdout=output)

        self.assertIn('0 expired reports are eligible', output.getvalue())
        self.assertIn('1 could not be safely inspected', output.getvalue())
        self.assertTrue(HealthReport.objects.filter(pk=report.pk).exists())


class ExtractionReliabilityTests(IsolatedPrivateReportStorageTestCase):
    def test_docx_multiple_paragraphs_tables_and_exact_provenance(self):
        with TemporaryDirectory(prefix='healthiq-docx-provenance-') as temp_directory:
            path = Path(temp_directory) / 'provenance.docx'
            document = docx.Document()
            document.add_paragraph('Laboratory Summary')
            document.add_paragraph('Collected on 2026-01-10')
            table_one = document.add_table(rows=2, cols=4)
            table_one.cell(0, 0).text = 'Test'
            table_one.cell(0, 1).text = 'Result'
            table_one.cell(0, 2).text = 'Unit'
            table_one.cell(0, 3).text = 'Range'
            table_one.cell(1, 0).text = 'Hemoglobin'
            table_one.cell(1, 1).text = '13.8'
            table_one.cell(1, 2).text = 'g/dL'
            table_one.cell(1, 3).text = '12.0 - 16.0'
            table_two = document.add_table(rows=2, cols=3)
            table_two.cell(0, 0).text = 'Analyte'
            table_two.cell(0, 1).text = 'Value'
            table_two.cell(0, 2).text = 'Reference'
            table_two.cell(1, 0).text = 'HDL'
            table_two.cell(1, 1).text = '55'
            table_two.cell(1, 2).text = 'mg/dL'
            document.save(path)

            extracted, provenance = extract_docx_content(path)

        row = 'Hemoglobin\t13.8\tg/dL\t12.0 - 16.0'
        source = provenance[row]
        if isinstance(source, list):
            source = source[-1]
        self.assertIn('Laboratory Summary', extracted)
        self.assertIn(row, extracted)
        self.assertEqual(source['table_index'], 1)
        self.assertEqual(source['row_index'], 2)
        self.assertEqual(source['column_indexes'], [1, 2, 3, 4])
        self.assertEqual(source['status'], 'Available')

        hdl_rows = [
            value for line, value in provenance.items()
            if line.startswith('HDL\t')
            for value in (value if isinstance(value, list) else [value])
        ]
        self.assertEqual(len(hdl_rows), 1)
        self.assertEqual(hdl_rows[0]['table_index'], 2)
        self.assertEqual(hdl_rows[0]['row_index'], 2)

    def test_xlsx_multiple_worksheets_blank_cells_and_exact_references(self):
        with TemporaryDirectory(prefix='healthiq-xlsx-provenance-') as temp_directory:
            path = Path(temp_directory) / 'provenance.xlsx'
            workbook = openpyxl.Workbook()
            first = workbook.active
            first.title = 'CBC Summary'
            first.append(['Patient', 'Hemoglobin', '13.8', 'g/dL'])
            first.append(['', 'Platelets', '', '10^3/uL'])
            second = workbook.create_sheet('Lipids')
            second.append(['Test', 'Result', 'Unit'])
            second.append(['HDL', 55, 'mg/dL'])
            second.append(['LDL', None, 'mg/dL'])
            workbook.save(path)
            workbook.close()

            extracted, provenance = extract_xlsx_content(path)

        hdl_line = 'HDL\t55\tmg/dL'
        hdl_source = provenance[hdl_line]
        if isinstance(hdl_source, list):
            hdl_source = hdl_source[-1]
        self.assertIn('Sheet: CBC Summary', extracted)
        self.assertIn('Sheet: Lipids', extracted)
        self.assertEqual(hdl_source['worksheet'], 'Lipids')
        self.assertEqual(hdl_source['row_index'], 2)
        self.assertEqual(hdl_source['cell_references'], ['A2', 'B2', 'C2'])

        platelet_provenance = [
            value
            for line, value in provenance.items()
            if line.startswith('Platelets')
            for value in (value if isinstance(value, list) else [value])
        ]
        self.assertEqual(len(platelet_provenance), 1)
        self.assertEqual(platelet_provenance[0]['worksheet'], 'CBC Summary')
        self.assertIn('B2', platelet_provenance[0]['cell_references'])

    def test_image_source_provenance_is_attached(self):
        line = OcrLine(
            text='LDL: 98 mg/dL',
            tokens=(),
            min_confidence=0.94,
            avg_confidence=0.94,
            low_confidence=False,
            page_number=1,
            source_identifier='Image 1',
        )
        rows = extract_structured_lab_results(
            'LDL: 98 mg/dL',
            ocr_lines=(line,),
            ocr_source=True,
            source_format='png',
        )
        self.assertEqual(rows[0]['provenance']['source'], 'Image 1')
        self.assertEqual(rows[0]['extraction_quality'], 'HIGH')

    def test_broken_wrapped_names_and_repeated_headers_are_handled_conservatively(self):
        rows = extract_structured_lab_results(
            'Test Name\tResult\tUnit\n'
            'Blood Glucose\n'
            'Fasting\t108.0\tmg/dL\n'
            'Test Name\tResult\tUnit\n'
            'Hemoglobin\t13.8\tg/dL',
            ocr_source=False,
        )
        names = [row['test_name'] for row in rows]
        self.assertIn('Blood Glucose Fasting', names)
        self.assertIn('Hemoglobin', names)
        self.assertNotIn('Test Name', names)

    def test_manual_correction_and_provenance_survive_reprocessing(self):
        user = get_user_model().objects.create_user(
            email='reprocess-owner@example.test',
            password='Reprocess-Test-Password-123!',
        )
        report = HealthReport.objects.create(
            user=user,
            file=ContentFile(b'%PDF-synthetic', name='reprocess.pdf'),
            original_filename='reprocess.pdf',
            source_format=HealthReport.SourceFormat.PDF,
            status=HealthReport.Status.PROCESSED,
            extracted_text='Hemoglobin\t13.8\tg/dL',
            reviewed_text='Hemoglobin\t14.2\tg/dL',
            ocr_reviewed=True,
            structured_results=[{
                'test_name': 'Hemoglobin',
                'value': '14.2',
                'unit': 'g/dL',
                'reference_range': '12.0 - 16.0',
                'review_status': 'user_reviewed',
                'uncertainty': 'Manually reviewed',
                'source_line': 'Hemoglobin\t13.8\tg/dL',
                'provenance': {
                    'status': 'Available',
                    'source': 'PDF page 2',
                    'format': 'pdf',
                    'page_number': 2,
                },
                'original_value': '13.8',
                'original_unit': 'g/dL',
            }],
        )
        result = SimpleNamespace(
            text='Hemoglobin\t13.8\tg/dL',
            page_count=2,
            extraction_method=HealthReport.ExtractionMethod.PDF_TEXT,
            ocr_used=False,
            ocr_warning='',
            raw_ocr_text='',
            ocr_lines=(),
        )
        with patch(
            'report_analyzer.services.processor.pdf_service.extract_pdf_content',
            return_value=result,
        ):
            process_saved_report(report)

        report.refresh_from_db()
        self.assertEqual(report.reviewed_text, 'Hemoglobin\t14.2\tg/dL')
        self.assertTrue(report.ocr_reviewed)
        row = report.structured_results[0]
        self.assertEqual(row['value'], '14.2')
        self.assertEqual(row['unit'], 'g/dL')
        self.assertEqual(row['review_status'], 'user_reviewed')
        self.assertEqual(row['provenance']['page_number'], 2)
        self.assertEqual(row['original_value'], '13.8')

    def test_pdf_page_provenance_is_attached_to_extracted_rows(self):
        line = OcrLine(
            text='HDL\t55\tmg/dL\t40-60',
            tokens=(),
            min_confidence=0.96,
            avg_confidence=0.96,
            low_confidence=False,
            page_number=3,
            source_identifier='PDF page 3',
        )
        rows = extract_structured_lab_results(
            'HDL\t55\tmg/dL\t40-60',
            ocr_lines=(line,),
            ocr_source=True,
            source_format='pdf',
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['provenance']['page_number'], 3)
        self.assertEqual(rows[0]['provenance']['source'], 'PDF page 3')
        self.assertEqual(rows[0]['extraction_quality'], 'HIGH')

    def test_missing_unit_and_low_confidence_require_manual_review(self):
        low_line = OcrLine(
            text='Hemoglobin: 13.8',
            tokens=(),
            min_confidence=0.70,
            avg_confidence=0.70,
            low_confidence=True,
        )
        rows = extract_structured_lab_results(
            'Hemoglobin: 13.8',
            ocr_lines=(low_line,),
            ocr_source=True,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['extraction_quality'], 'LOW')
        self.assertIn('Low OCR confidence', rows[0]['uncertainty'])

    def test_invalid_numeric_value_is_not_silently_accepted(self):
        rows = extract_structured_lab_results(
            'Glucose\tInfinity\tmg/dL',
            ocr_source=False,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['review_status'], 'manual_review_required')
        self.assertIn('Invalid', rows[0]['uncertainty'])

    def test_duplicate_and_conflict_decisions_preserve_all_rows(self):
        text = (
            'HDL\t55\tmg/dL\t40-60\n'
            'HDL\t55\tmg/dL\t40-60\n'
            'HDL\t58\tmg/dL\t40-60'
        )
        rows = extract_structured_lab_results(text, ocr_source=False)
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[1]['duplicate_warning'])
        self.assertTrue(rows[2]['conflict_warning'])
        self.assertEqual(rows[2]['extraction_quality'], 'MANUAL REVIEW REQUIRED')

    def test_comparator_decimal_and_unavailable_provenance_are_preserved(self):
        rows = extract_structured_lab_results(
            'Glucose\t<= 103.25\tmg/dL\t< 140',
            ocr_source=False,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['value'], '<= 103.25')
        self.assertEqual(rows[0]['unit'], 'mg/dL')
        self.assertEqual(
            rows[0]['provenance']['status'],
            'Unavailable',
        )

    def _get_detail_with_template_debug_check(self, report):
        import logging

        records = []

        class _CaptureHandler(logging.Handler):
            def emit(self, log_record):
                records.append(log_record)

        tpl_logger = logging.getLogger('django.template')
        prev_level = tpl_logger.level
        handler = _CaptureHandler(level=logging.DEBUG)
        tpl_logger.addHandler(handler)
        tpl_logger.setLevel(logging.DEBUG)
        try:
            response = self.client.get(
                reverse('report_analyzer:detail', kwargs={'pk': report.pk}),
            )
        finally:
            tpl_logger.removeHandler(handler)
            tpl_logger.setLevel(prev_level)

        template_errors = [
            rec.getMessage()
            for rec in records
            if 'Exception while resolving variable' in rec.getMessage()
            or (rec.exc_info and 'VariableDoesNotExist' in str(rec.exc_info[0]))
        ]
        return response, template_errors

    def test_detail_normalizes_missing_optional_fields_without_mutating_stored_ocr_data(self):
        user = get_user_model().objects.create_user(
            email='sparse-detail@example.test',
            password='Sparse-Detail-Password-123!',
        )
        self.client.force_login(user)

        sparse_rows = [
            {
                'test_name': 'HDL',
                'value': '55',
                'unit': 'mg/dL',
                'reference_range': '> 40',
                'review_status': 'low_confidence',
                'confidence': 0.65,
                'ocr_source': True,
                'provenance': {
                    'status': 'Available',
                    'source': 'PDF page 1',
                    'format': 'pdf',
                    'page_number': 1,
                },
            }
        ]
        report = HealthReport.objects.create(
            user=user,
            file=ContentFile(b'%PDF-synthetic', name='sparse-detail.pdf'),
            original_filename='sparse-detail.pdf',
            source_format=HealthReport.SourceFormat.PDF,
            status=HealthReport.Status.PROCESSED,
            ocr_used=True,
            extracted_text='HDL\t55\tmg/dL\t> 40',
            structured_results=sparse_rows,
        )

        response, template_errors = self._get_detail_with_template_debug_check(report)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(template_errors, [])

        # Presentation boundary normalizes optional fields safely.
        display_row = response.context['structured_rows'][0]
        self.assertIsNone(display_row['report_date'])
        self.assertEqual(display_row['duplicate_warning'], '')
        self.assertEqual(display_row['conflict_warning'], '')
        self.assertEqual(display_row['uncertainty'], '')
        self.assertEqual(display_row['provenance_display'], 'PDF page 1')

        # Stored OCR JSON in database must remain completely untouched.
        report.refresh_from_db()
        stored_row = report.structured_results[0]
        self.assertNotIn('report_date', stored_row)
        self.assertNotIn('duplicate_warning', stored_row)
        self.assertNotIn('conflict_warning', stored_row)

    def test_detail_renders_user_reviewed_duplicate_and_conflict_rows_without_warnings(self):
        user = get_user_model().objects.create_user(
            email='reviewed-warnings@example.test',
            password='Reviewed-Detail-Password-123!',
        )
        self.client.force_login(user)

        rows = extract_structured_lab_results(
            'HDL\t55\tmg/dL\t40-60\n'
            'HDL\t55\tmg/dL\t40-60\n'
            'HDL\t58\tmg/dL\t40-60',
            ocr_source=True,
        )
        # Drop duplicate_warning/conflict_warning on row 0 via user review submission,
        # while keeping rows 1 and 2 with duplicate & conflict warnings.
        report = HealthReport.objects.create(
            user=user,
            file=ContentFile(b'%PDF-synthetic', name='warnings-detail.pdf'),
            original_filename='warnings-detail.pdf',
            source_format=HealthReport.SourceFormat.PDF,
            status=HealthReport.Status.PROCESSED,
            ocr_used=True,
            extracted_text='HDL\t55\tmg/dL\t40-60\nHDL\t55\tmg/dL\t40-60\nHDL\t58\tmg/dL\t40-60',
            structured_results=rows,
        )

        # Render with duplicate and conflict warnings directly.
        resp_before, errs_before = self._get_detail_with_template_debug_check(report)
        self.assertEqual(resp_before.status_code, 200)
        self.assertEqual(errs_before, [])
        self.assertContains(resp_before, 'Likely duplicate measurement')
        self.assertContains(resp_before, 'Conflicting values were found')

        # Submit manual review correction for row 0 and re-render.
        review_resp = self.client.post(
            reverse('report_analyzer:review_results', kwargs={'pk': report.pk}),
            {
                'test_name_0': 'HDL',
                'value_0': '56',
                'unit_0': 'mg/dL',
                'reference_range_0': '40-60',
                'report_date_0': '2026-01-15',
                'test_name_1': 'HDL',
                'value_1': '55',
                'unit_1': 'mg/dL',
                'reference_range_1': '40-60',
                'report_date_1': '',
                'test_name_2': 'HDL',
                'value_2': '58',
                'unit_2': 'mg/dL',
                'reference_range_2': '40-60',
                'report_date_2': '',
            },
        )
        self.assertRedirects(
            review_resp,
            reverse('report_analyzer:detail', kwargs={'pk': report.pk}),
        )
        report.refresh_from_db()
        self.assertTrue(report.ocr_reviewed)
        self.assertEqual(report.structured_results[0]['review_status'], 'user_reviewed')
        self.assertEqual(report.structured_results[0]['value'], '56')
        self.assertEqual(report.structured_results[0]['report_date'], '2026-01-15')

        resp_after, errs_after = self._get_detail_with_template_debug_check(report)
        self.assertEqual(resp_after.status_code, 200)
        self.assertEqual(errs_after, [])
        self.assertContains(resp_after, 'User reviewed')
        self.assertContains(resp_after, 'value="2026-01-15"')
        self.assertContains(resp_after, 'Likely duplicate measurement')
        self.assertContains(resp_after, 'Conflicting values were found')
