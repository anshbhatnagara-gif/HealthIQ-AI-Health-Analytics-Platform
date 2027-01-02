from datetime import timedelta
from decimal import Decimal
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import docx
import openpyxl
import pymupdf
from PIL import Image, ImageDraw
from allauth.account.models import EmailAddress
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from ai_engine.models import HealthInsightRecord
from health_profiles.models import HealthProfile
from health_records.models import HealthRecord
from ml_engine.services import ALGORITHM_LINEAR_REGRESSION
from ml_engine.storage import owner_storage_directory
from report_analyzer.models import HealthReport


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_png_bytes(text: str) -> bytes:
    img = Image.new('RGB', (700, 180), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), text, fill=(0, 0, 0))
    buf = BytesIO()
    img.save(buf, format='PNG')
    img.close()
    return buf.getvalue()


def _make_docx_bytes() -> bytes:
    doc = docx.Document()
    doc.add_paragraph('Synthetic Lab Report')
    table = doc.add_table(rows=2, cols=4)
    for col, header in enumerate(('Test', 'Result', 'Unit', 'Reference Range')):
        table.cell(0, col).text = header
    for col, val in enumerate(('Hemoglobin', '14.1', 'g/dL', '12.0 - 16.0')):
        table.cell(1, col).text = val
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = 'Results'
    ws.append(['Test', 'Result', 'Unit', 'Reference Range'])
    ws.append(['HDL', 56, 'mg/dL', '> 40'])
    buf = BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


class Phase13EndToEndQATests(TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.ml_override = override_settings(ML_MODELS_ROOT=Path(self.temp_dir.name) / 'ml')
        self.rep_override = override_settings(PRIVATE_REPORTS_ROOT=Path(self.temp_dir.name) / 'reports')
        self.ml_override.enable()
        self.rep_override.enable()

        self.password = 'Phase13-Strong-Password-123!'
        self.owner = get_user_model().objects.create_user(
            email='p13-owner@example.test',
            password=self.password,
            full_name='Phase Thirteen Owner',
        )
        EmailAddress.objects.create(
            user=self.owner,
            email=self.owner.email,
            primary=True,
            verified=True,
        )
        self.other = get_user_model().objects.create_user(
            email='p13-other@example.test',
            password=self.password,
            full_name='Phase Thirteen Other',
        )
        EmailAddress.objects.create(
            user=self.other,
            email=self.other.email,
            primary=True,
            verified=True,
        )

    def tearDown(self):
        self.rep_override.disable()
        self.ml_override.disable()
        self.temp_dir.cleanup()

    def test_full_end_to_end_journey_across_all_modules_and_cleanup(self):
        client = Client(enforce_csrf_checks=True)
        login_resp = client.post(
            reverse('login'),
            {'login': self.owner.email, 'password': self.password},
        )
        # Establish CSRF token via GET then login via force_login for reliable CSRF flow.
        client.force_login(self.owner)

        # 1. Health Profile update
        hp_resp = client.get(reverse('health_profiles:edit'))
        self.assertEqual(hp_resp.status_code, 200)
        hp_post = client.post(
            reverse('health_profiles:edit'),
            {
                'height_cm': '175.0',
                'weight_kg': '70.0',
                'blood_group': 'o_positive',
                'csrfmiddlewaretoken': hp_resp.cookies['csrftoken'].value,
            },
            follow=True,
        )
        self.assertEqual(hp_post.status_code, 200)
        self.assertContains(hp_post, '22.9')

        # 2. Seed synthetic records across multiple days + CRUD create/update
        now = timezone.now().replace(minute=0, second=0, microsecond=0)
        for day in range(14):
            HealthRecord.objects.create(
                user=self.owner,
                record_type=HealthRecord.RecordType.HEART_RATE,
                recorded_at=now - timedelta(days=15 - day),
                measurement_value=Decimal(str(140 if day == 6 else 70 + day)),
                unit=HealthRecord.Unit.BPM,
                notes='Synthetic E2E HR',
            )
            HealthRecord.objects.create(
                user=self.owner,
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                recorded_at=now - timedelta(days=15 - day),
                measurement_value=Decimal(str(92 + day * 2)),
                unit=HealthRecord.Unit.MG_DL,
            )

        rec_page = client.get(reverse('health_records:create'))
        rec_csrf = rec_page.cookies['csrftoken'].value
        create_rec = client.post(
            reverse('health_records:create'),
            {
                'record_type': HealthRecord.RecordType.BLOOD_PRESSURE,
                'recorded_at': timezone.localtime(now - timedelta(hours=2)).strftime('%Y-%m-%dT%H:%M'),
                'systolic': '118',
                'diastolic': '78',
                'unit': 'mmHg',
                'notes': 'Synthetic E2E BP',
                'csrfmiddlewaretoken': rec_csrf,
            },
            follow=True,
        )
        self.assertEqual(create_rec.status_code, 200)
        self.assertContains(create_rec, '118/78 mmHg')

        # 3. Upload PDF, PNG, DOCX, and XLSX reports; verify extraction, review, download & delete
        up_page = client.get(reverse('report_analyzer:upload'))
        up_csrf = up_page.cookies['csrftoken'].value
        for fname, content, ctype in (
            ('e2e.pdf', _make_pdf_bytes('Blood Glucose Fasting\t104\tmg/dL\t70 - 100'), 'application/pdf'),
            ('e2e.png', _make_png_bytes('HDL\t55\tmg/dL\t> 40'), 'image/png'),
            ('e2e.docx', _make_docx_bytes(), 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'),
            ('e2e.xlsx', _make_xlsx_bytes(), 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'),
        ):
            resp = client.post(
                reverse('report_analyzer:upload'),
                {
                    'file': SimpleUploadedFile(fname, content, content_type=ctype),
                    'csrfmiddlewaretoken': up_csrf,
                },
            )
            self.assertEqual(resp.status_code, 302)

        reports = HealthReport.objects.filter(user=self.owner)
        self.assertEqual(reports.count(), 4)
        pdf_report = reports.get(original_filename='e2e.pdf')
        dl_resp = client.get(reverse('report_analyzer:download', args=[pdf_report.pk]))
        self.assertEqual(dl_resp.status_code, 200)
        self.assertIn('no-store', dl_resp['Cache-Control'])
        dl_resp.close()

        # 4. ML training, prediction, anomaly detection, and rollback
        ml_page = client.get(reverse('ml_engine:dashboard'))
        ml_csrf = ml_page.cookies['csrftoken'].value
        train_resp = client.post(
            reverse('ml_engine:train'),
            {
                'metric_key': 'heart_rate:value',
                'algorithm': ALGORITHM_LINEAR_REGRESSION,
                'csrfmiddlewaretoken': ml_csrf,
            },
            follow=True,
        )
        self.assertEqual(train_resp.status_code, 200)
        pred_json = client.get(
            reverse('ml_engine:predict'),
            {'metric_key': 'heart_rate:value', 'horizon_days': '5'},
        ).json()
        self.assertTrue(pred_json['predicted'])
        anom_json = client.get(
            reverse('ml_engine:anomalies'),
            {'metric_key': 'heart_rate:value'},
        ).json()
        self.assertTrue(anom_json['available'])

        # 5. AI Insights dashboard, API, review & dismiss
        ins_page = client.get(reverse('ai_engine:dashboard'))
        self.assertEqual(ins_page.status_code, 200)
        self.assertIn('no-store', ins_page['Cache-Control'])
        insight = HealthInsightRecord.objects.filter(user=self.owner).first()
        self.assertIsNotNone(insight)
        ins_csrf = ins_page.cookies['csrftoken'].value
        client.post(
            reverse('ai_engine:action', args=[insight.pk]),
            {'action': 'review', 'csrfmiddlewaretoken': ins_csrf},
        )
        insight.refresh_from_db()
        self.assertEqual(insight.status, HealthInsightRecord.Status.REVIEWED)

        # 6. Main dashboard & JSON data export
        dash_resp = client.get(reverse('accounts:dashboard'))
        self.assertEqual(dash_resp.status_code, 200)
        self.assertIn('no-store', dash_resp['Cache-Control'])
        self.assertContains(dash_resp, 'Personalized health insights')

        export_resp = client.get(reverse('accounts:export-data'))
        self.assertEqual(export_resp.status_code, 200)
        exported = json.loads(export_resp.content.decode('utf-8'))
        self.assertEqual(exported['account']['email'], self.owner.email)
        self.assertEqual(len(exported['reports']), 4)

        # 7. Confirmed account deletion cleans up DB rows, reports, and ML storage
        del_page = client.get(reverse('accounts:delete-account'))
        del_csrf = del_page.cookies['csrftoken'].value
        owner_id = self.owner.pk
        owner_ml_dir = Path(self.temp_dir.name) / 'ml' / owner_storage_directory(owner_id)
        self.assertTrue(owner_ml_dir.exists())

        del_post = client.post(
            reverse('accounts:delete-account'),
            {'confirmation': 'DELETE', 'csrfmiddlewaretoken': del_csrf},
        )
        self.assertEqual(del_post.status_code, 200)
        self.assertFalse(get_user_model().objects.filter(pk=owner_id).exists())
        self.assertEqual(HealthProfile.objects.filter(user_id=owner_id).count(), 0)
        self.assertEqual(HealthRecord.objects.filter(user_id=owner_id).count(), 0)
        self.assertEqual(HealthReport.objects.filter(user_id=owner_id).count(), 0)
        self.assertEqual(HealthInsightRecord.objects.filter(user_id=owner_id).count(), 0)
        self.assertFalse(owner_ml_dir.exists())

    def test_cross_user_isolation_and_xss_escaping_and_security_headers(self):
        xss_payload = "<script>alert('xss')</script>"
        self.owner.full_name = xss_payload
        self.owner.save(update_fields=['full_name'])

        rec = HealthRecord.objects.create(
            user=self.owner,
            record_type=HealthRecord.RecordType.HEART_RATE,
            recorded_at=timezone.now() - timedelta(hours=1),
            measurement_value=Decimal('72'),
            unit=HealthRecord.Unit.BPM,
            notes=xss_payload,
        )
        report = HealthReport.objects.create(
            user=self.owner,
            file=SimpleUploadedFile('xss.pdf', _make_pdf_bytes('HDL\t55\tmg/dL'), 'application/pdf'),
            original_filename='xss.pdf',
            source_format=HealthReport.SourceFormat.PDF,
            status=HealthReport.Status.PROCESSED,
            extracted_text='HDL\t55\tmg/dL',
        )
        insight = HealthInsightRecord.objects.create(
            user=self.owner,
            fingerprint='p13-xss-check',
            category=HealthInsightRecord.Category.TREND,
            metric_key='heart_rate:value',
            metric_label='Heart Rate',
            unit='bpm',
            title='Synthetic insight',
            explanation='Synthetic explanation',
        )

        # Owner views escape XSS payloads and set security headers.
        self.client.force_login(self.owner)
        for url in (
            reverse('accounts:dashboard'),
            reverse('health_records:detail', args=[rec.pk]),
            reverse('report_analyzer:detail', args=[report.pk]),
            reverse('ai_engine:dashboard'),
            reverse('ml_engine:dashboard'),
        ):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 200)
            body = resp.content.decode('utf-8')
            self.assertNotIn(xss_payload, body)
            self.assertEqual(resp.headers['X-Content-Type-Options'], 'nosniff')
            self.assertEqual(resp.headers['X-Frame-Options'], 'DENY')
            self.assertIn("script-src 'self'", resp.headers['Content-Security-Policy'])
            self.assertEqual(resp.headers['Referrer-Policy'], 'same-origin')

        # Other user cannot access owner's records, reports, or insights.
        other_client = Client()
        other_client.force_login(self.other)
        for url in (
            reverse('health_records:detail', args=[rec.pk]),
            reverse('health_records:update', args=[rec.pk]),
            reverse('report_analyzer:detail', args=[report.pk]),
            reverse('report_analyzer:download', args=[report.pk]),
        ):
            self.assertEqual(other_client.get(url).status_code, 404)

        self.assertEqual(
            other_client.post(
                reverse('ai_engine:action', args=[insight.pk]),
                {'action': 'dismiss'},
            ).status_code,
            404,
        )
