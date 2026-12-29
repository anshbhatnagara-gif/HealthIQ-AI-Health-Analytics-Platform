from datetime import timedelta
from decimal import Decimal

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.db import connection
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
from django.urls import reverse
from django.utils import timezone

from .models import HealthRecord


def valid_record_values(user, record_type):
    values = {
        'user': user,
        'record_type': record_type,
        'recorded_at': timezone.now() - timedelta(hours=1),
        'notes': '',
    }
    if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        values.update(systolic=120, diastolic=80, unit=HealthRecord.Unit.MMHG)
    elif record_type == HealthRecord.RecordType.HEART_RATE:
        values.update(measurement_value=Decimal('72'), unit=HealthRecord.Unit.BPM)
    elif record_type == HealthRecord.RecordType.BLOOD_GLUCOSE:
        values.update(measurement_value=Decimal('95.5'), unit=HealthRecord.Unit.MG_DL)
    elif record_type == HealthRecord.RecordType.BODY_TEMPERATURE:
        values.update(measurement_value=Decimal('36.7'), unit=HealthRecord.Unit.CELSIUS)
    return values


class HealthRecordModelTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            email='record-model@example.com',
            password='Secure-Record-Password-123!',
        )

    def test_create_valid_record_for_each_type(self):
        for record_type in HealthRecord.RecordType.values:
            with self.subTest(record_type=record_type):
                record = HealthRecord.objects.create(
                    **valid_record_values(self.user, record_type)
                )
                self.assertEqual(record.user, self.user)
                self.assertEqual(record.record_type, record_type)

    def test_blood_pressure_requires_both_values(self):
        record = HealthRecord(**valid_record_values(
            self.user,
            HealthRecord.RecordType.BLOOD_PRESSURE,
        ))
        record.diastolic = None

        with self.assertRaises(ValidationError) as error:
            record.save()

        self.assertIn('diastolic', error.exception.message_dict)

    def test_blood_pressure_systolic_must_exceed_diastolic(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.BLOOD_PRESSURE)
        values.update(systolic=80, diastolic=120)

        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()

        self.assertIn('systolic', error.exception.message_dict)

    def test_blood_pressure_rejects_other_measurement_value(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.BLOOD_PRESSURE)
        values['measurement_value'] = Decimal('120')

        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()

        self.assertIn('measurement_value', error.exception.message_dict)

    def test_heart_rate_requires_value_and_expected_unit(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.HEART_RATE)
        values['measurement_value'] = None

        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()

        self.assertIn('measurement_value', error.exception.message_dict)

        values['measurement_value'] = Decimal('72')
        values['unit'] = HealthRecord.Unit.MG_DL
        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()
        self.assertIn('unit', error.exception.message_dict)

    def test_blood_glucose_rejects_unreasonable_measurement(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.BLOOD_GLUCOSE)
        values['measurement_value'] = Decimal('10001')

        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()

        self.assertIn('measurement_value', error.exception.message_dict)

    def test_blood_glucose_requires_measurement_and_expected_unit(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.BLOOD_GLUCOSE)
        values['measurement_value'] = None
        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()
        self.assertIn('measurement_value', error.exception.message_dict)

        values['measurement_value'] = Decimal('95')
        values['unit'] = HealthRecord.Unit.BPM
        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()
        self.assertIn('unit', error.exception.message_dict)

    def test_temperature_requires_value_and_valid_temperature_unit(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.BODY_TEMPERATURE)
        values['measurement_value'] = None
        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()
        self.assertIn('measurement_value', error.exception.message_dict)

        values['measurement_value'] = Decimal('36.7')
        values['unit'] = HealthRecord.Unit.BPM
        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()
        self.assertIn('unit', error.exception.message_dict)

    def test_temperature_rejects_technically_invalid_value(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.BODY_TEMPERATURE)
        values['measurement_value'] = Decimal('101')

        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()

        self.assertIn('measurement_value', error.exception.message_dict)

    def test_future_measurement_time_is_rejected(self):
        values = valid_record_values(self.user, HealthRecord.RecordType.HEART_RATE)
        values['recorded_at'] = timezone.now() + timedelta(days=1)

        with self.assertRaises(ValidationError) as error:
            HealthRecord(**values).full_clean()

        self.assertIn('recorded_at', error.exception.message_dict)


class HealthRecordViewsTests(TestCase):
    def setUp(self):
        self.password = 'Secure-Record-Password-123!'
        self.user = get_user_model().objects.create_user(
            email='record-owner@example.com',
            password=self.password,
        )
        self.other_user = get_user_model().objects.create_user(
            email='another-owner@example.com',
            password=self.password,
        )

    def login(self, user=None):
        user = user or self.user
        self.assertTrue(self.client.login(email=user.email, password=self.password))

    def create_record(self, user=None, record_type=HealthRecord.RecordType.BLOOD_PRESSURE):
        values = valid_record_values(user or self.user, record_type)
        values['notes'] = 'Private test measurement'
        return HealthRecord.objects.create(
            **values
        )

    def form_data(self, record_type=HealthRecord.RecordType.BLOOD_PRESSURE):
        values = {
            'record_type': record_type,
            'recorded_at': timezone.localtime(
                timezone.now() - timedelta(hours=1)
            ).strftime('%Y-%m-%dT%H:%M'),
            'notes': 'Private test measurement',
        }
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            values.update(systolic='120', diastolic='80', unit='mmHg')
        elif record_type == HealthRecord.RecordType.HEART_RATE:
            values.update(measurement_value='72', unit='BPM')
        elif record_type == HealthRecord.RecordType.BLOOD_GLUCOSE:
            values.update(measurement_value='95.5', unit='mg/dL')
        elif record_type == HealthRecord.RecordType.BODY_TEMPERATURE:
            values.update(measurement_value='36.7', unit='°C')
        return values

    def test_all_record_pages_require_login(self):
        record = self.create_record()
        urls = [
            reverse('health_records:list'),
            reverse('health_records:create'),
            reverse('health_records:detail', args=[record.pk]),
            reverse('health_records:update', args=[record.pk]),
            reverse('health_records:delete', args=[record.pk]),
        ]

        for url in urls:
            with self.subTest(url=url):
                response = self.client.get(url)
                self.assertEqual(response.status_code, 302)
                self.assertIn(reverse('login'), response.url)

    def test_list_shows_only_authenticated_users_records(self):
        own_record = self.create_record()
        self.create_record(
            user=self.other_user,
            record_type=HealthRecord.RecordType.HEART_RATE,
        )
        self.login()

        response = self.client.get(reverse('health_records:list'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, own_record.measurement_summary)
        self.assertNotContains(response, '72.00 BPM')

    def test_empty_list_shows_empty_state(self):
        self.login()

        response = self.client.get(reverse('health_records:list'))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'No health records yet')

    def test_large_list_is_paginated_with_stable_owner_scoped_ordering(self):
        now = timezone.now()
        own_records = [
            HealthRecord(
                user=self.user,
                record_type=HealthRecord.RecordType.HEART_RATE,
                recorded_at=now - timedelta(minutes=index),
                measurement_value=Decimal(str(70 + (index % 20))),
                unit=HealthRecord.Unit.BPM,
            )
            for index in range(60)
        ]
        HealthRecord.objects.bulk_create(own_records)
        HealthRecord.objects.create(
            **valid_record_values(
                self.other_user,
                HealthRecord.RecordType.HEART_RATE,
            )
        )
        self.client.force_login(self.user)

        with CaptureQueriesContext(connection) as queries:
            first_page = self.client.get(
                reverse('health_records:list'),
                {'page': 1},
            )
            second_page = self.client.get(
                reverse('health_records:list'),
                {'page': 2},
            )

        self.assertEqual(first_page.status_code, 200)
        self.assertEqual(second_page.status_code, 200)
        self.assertEqual(len(first_page.context['records']), 25)
        self.assertEqual(len(second_page.context['records']), 25)
        first_ids = {record.pk for record in first_page.context['records']}
        second_ids = {record.pk for record in second_page.context['records']}
        self.assertTrue(first_ids.isdisjoint(second_ids))
        self.assertContains(first_page, 'Page 1 of 3')
        self.assertContains(second_page, 'Page 2 of 3')
        self.assertLessEqual(len(queries), 10)

    def test_create_and_edit_forms_render(self):
        record = self.create_record()
        self.login()

        create_response = self.client.get(reverse('health_records:create'))
        edit_response = self.client.get(
            reverse('health_records:update', args=[record.pk])
        )

        self.assertEqual(create_response.status_code, 200)
        self.assertTemplateUsed(
            create_response,
            'health_records/add_health_record.html',
        )
        self.assertEqual(edit_response.status_code, 200)
        self.assertTemplateUsed(
            edit_response,
            'health_records/edit_health_record.html',
        )

    def test_add_record_assigns_request_user_not_submitted_user_id(self):
        self.login()
        data = self.form_data()
        data['user'] = self.other_user.pk

        response = self.client.post(reverse('health_records:create'), data)

        record = HealthRecord.objects.get()
        self.assertRedirects(
            response,
            reverse('health_records:detail', args=[record.pk]),
        )
        self.assertEqual(record.user, self.user)

    def test_add_all_record_types(self):
        self.login()

        for record_type in HealthRecord.RecordType.values:
            with self.subTest(record_type=record_type):
                response = self.client.post(
                    reverse('health_records:create'),
                    self.form_data(record_type),
                )
                self.assertEqual(response.status_code, 302)

        self.assertEqual(HealthRecord.objects.filter(user=self.user).count(), 4)

    def test_detail_shows_measurement_and_notes(self):
        record = self.create_record()
        self.login()

        response = self.client.get(
            reverse('health_records:detail', args=[record.pk])
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '120/80 mmHg')
        self.assertContains(response, 'Private test measurement')

    def test_edit_updates_own_record(self):
        record = self.create_record()
        self.login()
        data = self.form_data(HealthRecord.RecordType.HEART_RATE)
        data['notes'] = 'Updated private note'

        response = self.client.post(
            reverse('health_records:update', args=[record.pk]),
            data,
        )

        self.assertRedirects(
            response,
            reverse('health_records:detail', args=[record.pk]),
        )
        record.refresh_from_db()
        self.assertEqual(record.record_type, HealthRecord.RecordType.HEART_RATE)
        self.assertEqual(record.measurement_value, Decimal('72'))
        self.assertEqual(record.notes, 'Updated private note')

    def test_delete_requires_confirmation_then_deletes_on_post(self):
        record = self.create_record()
        self.login()

        confirmation = self.client.get(
            reverse('health_records:delete', args=[record.pk])
        )
        self.assertEqual(confirmation.status_code, 200)
        self.assertContains(confirmation, 'Delete this health record')

        response = self.client.post(
            reverse('health_records:delete', args=[record.pk])
        )

        self.assertRedirects(response, reverse('health_records:list'))
        self.assertFalse(HealthRecord.objects.filter(pk=record.pk).exists())

    def test_other_user_cannot_view_edit_or_delete_record(self):
        record = self.create_record()
        self.login(self.other_user)

        detail = self.client.get(
            reverse('health_records:detail', args=[record.pk])
        )
        edit = self.client.get(
            reverse('health_records:update', args=[record.pk])
        )
        delete = self.client.get(
            reverse('health_records:delete', args=[record.pk])
        )

        self.assertEqual(detail.status_code, 404)
        self.assertEqual(edit.status_code, 404)
        self.assertEqual(delete.status_code, 404)

    def test_other_user_cannot_modify_or_delete_record_by_post(self):
        record = self.create_record()
        self.login(self.other_user)

        edit_response = self.client.post(
            reverse('health_records:update', args=[record.pk]),
            self.form_data(HealthRecord.RecordType.HEART_RATE),
        )
        delete_response = self.client.post(
            reverse('health_records:delete', args=[record.pk])
        )

        self.assertEqual(edit_response.status_code, 404)
        self.assertEqual(delete_response.status_code, 404)
        self.assertTrue(HealthRecord.objects.filter(pk=record.pk, user=self.user).exists())

    def test_invalid_missing_blood_pressure_field_is_rejected(self):
        self.login()
        data = self.form_data()
        data['systolic'] = ''

        response = self.client.post(reverse('health_records:create'), data)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Enter the systolic blood pressure')
        self.assertFalse(HealthRecord.objects.exists())

    def test_invalid_mismatched_unit_is_rejected(self):
        self.login()
        data = self.form_data(HealthRecord.RecordType.HEART_RATE)
        data['unit'] = 'mg/dL'

        response = self.client.post(reverse('health_records:create'), data)

        self.assertEqual(response.status_code, 200)
        self.assertFalse(HealthRecord.objects.exists())

    def test_irrelevant_measurement_fields_are_rejected(self):
        self.login()
        data = self.form_data(HealthRecord.RecordType.HEART_RATE)
        data['systolic'] = '120'

        response = self.client.post(reverse('health_records:create'), data)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Systolic pressure only applies')
        self.assertFalse(HealthRecord.objects.exists())

    def test_future_measurement_time_is_rejected(self):
        self.login()
        data = self.form_data(HealthRecord.RecordType.HEART_RATE)
        data['recorded_at'] = timezone.localtime(
            timezone.now() + timedelta(days=1)
        ).strftime('%Y-%m-%dT%H:%M')

        response = self.client.post(reverse('health_records:create'), data)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'cannot be in the future')
        self.assertFalse(HealthRecord.objects.exists())

    def test_create_invalid_post_and_edit_forms_have_no_template_debug_errors(self):
        import logging

        self.login()
        record = self.create_record()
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
            create_get = self.client.get(reverse('health_records:create'))
            invalid_data = self.form_data()
            invalid_data['systolic'] = ''
            invalid_data['diastolic'] = '84'
            invalid_data['notes'] = 'Preserved bound note'
            create_invalid_post = self.client.post(
                reverse('health_records:create'),
                invalid_data,
            )
            edit_invalid_data = self.form_data()
            edit_invalid_data['systolic'] = ''
            edit_invalid_post = self.client.post(
                reverse('health_records:update', args=[record.pk]),
                edit_invalid_data,
            )
        finally:
            tpl_logger.removeHandler(handler)
            tpl_logger.setLevel(prev_level)

        self.assertEqual(create_get.status_code, 200)
        self.assertIsNone(create_get.context['record'])
        self.assertContains(create_get, 'Add record')
        self.assertContains(create_get, reverse('health_records:list'))

        self.assertEqual(create_invalid_post.status_code, 200)
        self.assertIsNone(create_invalid_post.context['record'])
        self.assertTrue(create_invalid_post.context['form'].is_bound)
        self.assertContains(create_invalid_post, 'Enter the systolic blood pressure')
        self.assertContains(create_invalid_post, 'value="84"')
        self.assertContains(create_invalid_post, 'Preserved bound note')
        self.assertContains(create_invalid_post, 'Add record')
        self.assertContains(create_invalid_post, reverse('health_records:list'))

        self.assertEqual(edit_invalid_post.status_code, 200)
        self.assertEqual(edit_invalid_post.context['record'], record)
        self.assertTrue(edit_invalid_post.context['form'].is_bound)
        self.assertContains(edit_invalid_post, 'Enter the systolic blood pressure')
        self.assertContains(edit_invalid_post, 'Save changes')
        self.assertContains(
            edit_invalid_post,
            reverse('health_records:detail', args=[record.pk]),
        )

        template_errors = [
            rec.getMessage()
            for rec in records
            if 'Exception while resolving variable' in rec.getMessage()
            or (rec.exc_info and 'VariableDoesNotExist' in str(rec.exc_info[0]))
        ]
        self.assertEqual(template_errors, [])
