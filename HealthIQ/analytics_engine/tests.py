from datetime import datetime, time, timedelta
from decimal import Decimal
from unittest.mock import patch

import numpy as np
import pandas as pd
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.core.exceptions import PermissionDenied, ValidationError
from django.test import TestCase
from django.utils import timezone

from health_records.models import HealthRecord

from .services import (
    build_descriptive_summary,
    get_blood_glucose_analytics,
    get_blood_pressure_analytics,
    get_body_temperature_analytics,
    get_heart_rate_analytics,
    get_user_record_time_series,
    get_user_records_dataframe,
    get_user_records_queryset,
)
from .services.records import DATAFRAME_COLUMNS


class AnalyticsRecordServicesTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='analytics-owner@example.test',
            password='Analytics-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='analytics-other@example.test',
            password='Analytics-Test-Password-123!',
        )
        self.now = timezone.now()

    def create_record(
        self,
        *,
        user=None,
        record_type=HealthRecord.RecordType.HEART_RATE,
        recorded_at=None,
        systolic=None,
        diastolic=None,
        measurement_value=Decimal('72'),
        unit=HealthRecord.Unit.BPM,
        notes='Private synthetic test note',
    ):
        return HealthRecord.objects.create(
            user=user or self.user,
            record_type=record_type,
            recorded_at=recorded_at or self.now - timedelta(hours=1),
            systolic=systolic,
            diastolic=diastolic,
            measurement_value=measurement_value,
            unit=unit,
            notes=notes,
        )

    def test_queryset_and_dataframe_are_scoped_to_authenticated_user(self):
        own = self.create_record()
        other = self.create_record(user=self.other_user)

        queryset = get_user_records_queryset(self.user)
        dataframe = get_user_records_dataframe(self.user)

        self.assertEqual(list(queryset.values_list('pk', flat=True)), [own.pk])
        self.assertEqual(dataframe['record_id'].tolist(), [own.pk])
        self.assertNotIn(other.pk, dataframe['record_id'].tolist())
        self.assertNotIn('user_id', dataframe.columns)
        self.assertNotIn('notes', dataframe.columns)

    def test_anonymous_users_cannot_retrieve_health_records(self):
        with self.assertRaises(PermissionDenied):
            get_user_records_queryset(AnonymousUser())
        with self.assertRaises(PermissionDenied):
            get_user_records_dataframe(AnonymousUser())

    def test_date_range_includes_both_calendar_dates(self):
        start_date = timezone.localdate() - timedelta(days=5)
        end_date = timezone.localdate() - timedelta(days=3)
        tz = timezone.get_current_timezone()
        before_start = timezone.make_aware(
            datetime.combine(start_date - timedelta(days=1), time(12)),
            tz,
        )
        on_start = timezone.make_aware(datetime.combine(start_date, time(12)), tz)
        on_end = timezone.make_aware(
            datetime.combine(end_date, time(23, 59)),
            tz,
        )
        after_end = timezone.make_aware(
            datetime.combine(end_date + timedelta(days=1), time(12)),
            tz,
        )
        before = self.create_record(recorded_at=before_start)
        first = self.create_record(recorded_at=on_start)
        last = self.create_record(recorded_at=on_end)
        after = self.create_record(recorded_at=after_end)

        records = get_user_records_queryset(
            self.user,
            start_date=start_date,
            end_date=end_date,
        )

        self.assertEqual(
            set(records.values_list('pk', flat=True)),
            {first.pk, last.pk},
        )
        self.assertNotIn(before.pk, records.values_list('pk', flat=True))
        self.assertNotIn(after.pk, records.values_list('pk', flat=True))

    def test_datetime_range_filters_to_exact_inclusive_instants(self):
        instant = self.now - timedelta(days=2)
        matching = self.create_record(recorded_at=instant)
        self.create_record(recorded_at=instant - timedelta(microseconds=1))
        self.create_record(recorded_at=instant + timedelta(microseconds=1))

        records = get_user_records_queryset(
            self.user,
            start_date=instant,
            end_date=instant,
        )

        self.assertEqual(list(records.values_list('pk', flat=True)), [matching.pk])

    def test_naive_datetime_bounds_are_interpreted_in_current_timezone(self):
        instant = timezone.localtime(self.now - timedelta(days=2)).replace(tzinfo=None)
        record = self.create_record(
            recorded_at=timezone.make_aware(instant, timezone.get_current_timezone())
        )

        records = get_user_records_queryset(
            self.user,
            start_date=instant,
            end_date=instant,
        )

        self.assertEqual(list(records.values_list('pk', flat=True)), [record.pk])

    def test_invalid_date_ranges_and_record_types_are_rejected(self):
        with self.assertRaises(ValidationError):
            get_user_records_queryset(
                self.user,
                start_date=timezone.localdate(),
                end_date=timezone.localdate() - timedelta(days=1),
            )
        with self.assertRaises(ValidationError):
            get_user_records_queryset(self.user, start_date='not-a-date')
        with self.assertRaises(ValidationError):
            get_user_records_queryset(self.user, record_type='unknown')

    def test_empty_dataframe_has_stable_chart_ready_columns(self):
        dataframe = get_user_records_dataframe(self.user)

        self.assertTrue(dataframe.empty)
        self.assertEqual(tuple(dataframe.columns), DATAFRAME_COLUMNS)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(dataframe['recorded_at']))

    def test_record_type_filter_and_time_series_are_sorted(self):
        first_time = self.now - timedelta(days=3)
        last_time = self.now - timedelta(days=1)
        last = self.create_record(recorded_at=last_time)
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            recorded_at=first_time,
            systolic=120,
            diastolic=80,
            measurement_value=None,
            unit=HealthRecord.Unit.MMHG,
        )
        first = self.create_record(recorded_at=first_time)
        self.create_record(user=self.other_user, recorded_at=first_time)

        series = get_user_record_time_series(
            self.user,
            HealthRecord.RecordType.HEART_RATE,
        )

        self.assertEqual(series['record_id'].tolist(), [first.pk, last.pk])
        self.assertTrue(series['recorded_at'].is_monotonic_increasing)
        self.assertEqual(
            get_user_records_dataframe(
                self.user,
                record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            )['record_id'].tolist(),
            [HealthRecord.objects.get(record_type=HealthRecord.RecordType.BLOOD_PRESSURE).pk],
        )

    def test_summary_calculates_type_specific_statistics_and_separates_units(self):
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            systolic=120,
            diastolic=80,
            measurement_value=None,
            unit=HealthRecord.Unit.MMHG,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            systolic=140,
            diastolic=90,
            measurement_value=None,
            unit=HealthRecord.Unit.MMHG,
        )
        self.create_record(measurement_value=Decimal('60'))
        self.create_record(measurement_value=Decimal('80'))
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            measurement_value=Decimal('90'),
            unit=HealthRecord.Unit.MG_DL,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            measurement_value=Decimal('110'),
            unit=HealthRecord.Unit.MG_DL,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            measurement_value=Decimal('20'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            measurement_value=Decimal('68'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )

        summaries = build_descriptive_summary(
            get_user_records_dataframe(self.user)
        )
        by_type_and_unit = {
            (summary['record_type'], summary['unit']): summary
            for summary in summaries
        }

        blood_pressure = by_type_and_unit[
            (HealthRecord.RecordType.BLOOD_PRESSURE, HealthRecord.Unit.MMHG)
        ]
        heart_rate = by_type_and_unit[
            (HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        ]
        blood_glucose = by_type_and_unit[
            (HealthRecord.RecordType.BLOOD_GLUCOSE, HealthRecord.Unit.MG_DL)
        ]
        celsius = by_type_and_unit[
            (HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS)
        ]
        fahrenheit = by_type_and_unit[
            (HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.FAHRENHEIT)
        ]

        self.assertEqual(blood_pressure['count'], 2)
        self.assertEqual(blood_pressure['mean_systolic'], 130.0)
        self.assertEqual(blood_pressure['mean_diastolic'], 85.0)
        self.assertEqual(heart_rate['mean'], 70.0)
        self.assertEqual(heart_rate['median'], 70.0)
        self.assertEqual(blood_glucose['mean'], 100.0)
        self.assertEqual(blood_glucose['min'], 90.0)
        self.assertEqual(blood_glucose['max'], 110.0)
        self.assertEqual(celsius['mean'], 20.0)
        self.assertEqual(fahrenheit['mean'], 68.0)
        self.assertEqual(len(summaries), 5)

    def test_summary_ignores_missing_and_non_finite_measurements(self):
        self.create_record()
        dataframe = get_user_records_dataframe(self.user)
        invalid_rows = dataframe.copy()
        invalid_rows['record_id'] = [999]
        invalid_rows['measurement_value'] = [np.inf]
        missing_rows = dataframe.copy()
        missing_rows['record_id'] = [1000]
        missing_rows['measurement_value'] = [np.nan]
        combined = pd.concat([dataframe, invalid_rows, missing_rows], ignore_index=True)

        summary = build_descriptive_summary(combined)

        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]['count'], 1)
        self.assertEqual(summary[0]['mean'], 72.0)

    def test_summary_handles_empty_data_and_rejects_malformed_input(self):
        self.assertEqual(build_descriptive_summary(pd.DataFrame()), [])
        with self.assertRaises(TypeError):
            build_descriptive_summary([])
        with self.assertRaises(ValidationError):
            build_descriptive_summary(pd.DataFrame([{'record_type': 'heart_rate'}]))

    def test_blood_pressure_analytics_returns_separate_statistics_and_trend(self):
        older = self.now - timedelta(days=2)
        newer = self.now - timedelta(days=1)
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            recorded_at=newer,
            systolic=150,
            diastolic=70,
            measurement_value=None,
            unit=HealthRecord.Unit.MMHG,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            recorded_at=older,
            systolic=120,
            diastolic=80,
            measurement_value=None,
            unit=HealthRecord.Unit.MMHG,
        )

        result = get_blood_pressure_analytics(self.user)
        pressure = result['unit_results'][0]

        self.assertEqual(result['measurement_count'], 2)
        self.assertEqual(pressure['unit'], HealthRecord.Unit.MMHG)
        self.assertEqual(pressure['statistics']['average_systolic'], 135.0)
        self.assertEqual(pressure['statistics']['average_diastolic'], 75.0)
        self.assertEqual(pressure['statistics']['minimum_systolic'], 120.0)
        self.assertEqual(pressure['statistics']['maximum_systolic'], 150.0)
        self.assertEqual(pressure['statistics']['minimum_diastolic'], 70.0)
        self.assertEqual(pressure['statistics']['maximum_diastolic'], 80.0)
        self.assertEqual(
            [point['systolic'] for point in pressure['trend']],
            [120.0, 150.0],
        )
        self.assertLess(
            pressure['trend'][0]['recorded_at'],
            pressure['trend'][1]['recorded_at'],
        )

    def test_heart_rate_analytics_calculates_statistics_and_private_safe_trend(self):
        self.create_record(
            recorded_at=self.now - timedelta(days=2),
            measurement_value=Decimal('60'),
        )
        self.create_record(
            recorded_at=self.now - timedelta(days=1),
            measurement_value=Decimal('100'),
        )

        result = get_heart_rate_analytics(self.user)
        heart_rate = result['unit_results'][0]

        self.assertEqual(result['measurement_count'], 2)
        self.assertEqual(heart_rate['statistics'], {
            'average': 80.0,
            'minimum': 60.0,
            'maximum': 100.0,
        })
        self.assertEqual([point['value'] for point in heart_rate['trend']], [60, 100])
        self.assertEqual(
            set(heart_rate['trend'][0]),
            {'recorded_at', 'unit', 'value'},
        )
        self.assertNotIn('notes', result)
        self.assertNotIn('record_id', heart_rate['trend'][0])

    def test_blood_glucose_analytics_calculates_measurement_statistics(self):
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            recorded_at=self.now - timedelta(days=2),
            measurement_value=Decimal('90'),
            unit=HealthRecord.Unit.MG_DL,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            recorded_at=self.now - timedelta(days=1),
            measurement_value=Decimal('120'),
            unit=HealthRecord.Unit.MG_DL,
        )

        result = get_blood_glucose_analytics(self.user)
        glucose = result['unit_results'][0]

        self.assertEqual(result['measurement_count'], 2)
        self.assertEqual(glucose['statistics']['average'], 105.0)
        self.assertEqual(glucose['statistics']['minimum'], 90.0)
        self.assertEqual(glucose['statistics']['maximum'], 120.0)
        self.assertEqual(
            [point['value'] for point in glucose['trend']],
            [90.0, 120.0],
        )

    def test_temperature_analytics_keeps_units_separate(self):
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            measurement_value=Decimal('20'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            measurement_value=Decimal('68'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )

        result = get_body_temperature_analytics(self.user)
        groups = {item['unit']: item for item in result['unit_results']}

        self.assertEqual(result['measurement_count'], 2)
        self.assertEqual(set(groups), {
            HealthRecord.Unit.CELSIUS,
            HealthRecord.Unit.FAHRENHEIT,
        })
        self.assertEqual(groups[HealthRecord.Unit.CELSIUS]['statistics']['average'], 20.0)
        self.assertEqual(groups[HealthRecord.Unit.FAHRENHEIT]['statistics']['average'], 68.0)
        self.assertEqual(groups[HealthRecord.Unit.CELSIUS]['trend'][0]['value'], 20.0)
        self.assertEqual(groups[HealthRecord.Unit.FAHRENHEIT]['trend'][0]['value'], 68.0)

    def test_metric_analytics_returns_empty_groups_for_empty_dataset(self):
        functions = (
            get_blood_pressure_analytics,
            get_heart_rate_analytics,
            get_blood_glucose_analytics,
            get_body_temperature_analytics,
        )
        for function in functions:
            with self.subTest(function=function.__name__):
                result = function(self.user)
                self.assertEqual(result['measurement_count'], 0)
                self.assertEqual(result['unit_results'], [])

    def test_metric_analytics_handles_single_measurement(self):
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            measurement_value=Decimal('99.5'),
            unit=HealthRecord.Unit.MG_DL,
        )

        result = get_blood_glucose_analytics(self.user)
        glucose = result['unit_results'][0]

        self.assertEqual(result['measurement_count'], 1)
        self.assertEqual(glucose['statistics']['average'], 99.5)
        self.assertEqual(glucose['statistics']['minimum'], 99.5)
        self.assertEqual(glucose['statistics']['maximum'], 99.5)
        self.assertEqual(len(glucose['trend']), 1)

    def test_metric_analytics_ignores_missing_and_non_finite_values(self):
        timestamp = self.now - timedelta(hours=1)
        dataframe = pd.DataFrame([
            {
                'record_id': 1,
                'record_type': HealthRecord.RecordType.HEART_RATE,
                'recorded_at': timestamp,
                'systolic': np.nan,
                'diastolic': np.nan,
                'measurement_value': 72.0,
                'unit': HealthRecord.Unit.BPM,
            },
            {
                'record_id': 2,
                'record_type': HealthRecord.RecordType.HEART_RATE,
                'recorded_at': timestamp,
                'systolic': np.nan,
                'diastolic': np.nan,
                'measurement_value': np.nan,
                'unit': HealthRecord.Unit.BPM,
            },
            {
                'record_id': 3,
                'record_type': HealthRecord.RecordType.HEART_RATE,
                'recorded_at': timestamp,
                'systolic': np.nan,
                'diastolic': np.nan,
                'measurement_value': np.inf,
                'unit': HealthRecord.Unit.BPM,
            },
        ])

        with patch(
            'analytics_engine.services.metrics.get_user_records_dataframe',
            return_value=dataframe,
        ):
            result = get_heart_rate_analytics(self.user)

        self.assertEqual(result['measurement_count'], 1)
        self.assertEqual(result['unit_results'][0]['statistics']['average'], 72.0)
        self.assertEqual(len(result['unit_results'][0]['trend']), 1)

    def test_blood_pressure_analytics_ignores_missing_or_non_finite_components(self):
        timestamp = self.now - timedelta(hours=1)
        dataframe = pd.DataFrame([
            {
                'record_id': 1,
                'record_type': HealthRecord.RecordType.BLOOD_PRESSURE,
                'recorded_at': timestamp,
                'systolic': 120,
                'diastolic': 80,
                'measurement_value': np.nan,
                'unit': HealthRecord.Unit.MMHG,
            },
            {
                'record_id': 2,
                'record_type': HealthRecord.RecordType.BLOOD_PRESSURE,
                'recorded_at': timestamp,
                'systolic': np.nan,
                'diastolic': 80,
                'measurement_value': np.nan,
                'unit': HealthRecord.Unit.MMHG,
            },
            {
                'record_id': 3,
                'record_type': HealthRecord.RecordType.BLOOD_PRESSURE,
                'recorded_at': timestamp,
                'systolic': 140,
                'diastolic': np.inf,
                'measurement_value': np.nan,
                'unit': HealthRecord.Unit.MMHG,
            },
        ])

        with patch(
            'analytics_engine.services.metrics.get_user_records_dataframe',
            return_value=dataframe,
        ):
            result = get_blood_pressure_analytics(self.user)

        pressure = result['unit_results'][0]
        self.assertEqual(result['measurement_count'], 1)
        self.assertEqual(pressure['statistics']['average_systolic'], 120.0)
        self.assertEqual(pressure['statistics']['average_diastolic'], 80.0)
        self.assertEqual(len(pressure['trend']), 1)

    def test_metric_analytics_applies_date_range_and_user_isolation(self):
        in_range = self.now - timedelta(days=5)
        outside_range = self.now - timedelta(days=1)
        self.create_record(recorded_at=in_range, measurement_value=Decimal('64'))
        self.create_record(recorded_at=outside_range, measurement_value=Decimal('90'))
        self.create_record(
            user=self.other_user,
            recorded_at=in_range,
            measurement_value=Decimal('200'),
        )

        result = get_heart_rate_analytics(
            self.user,
            start_date=timezone.localdate() - timedelta(days=5),
            end_date=timezone.localdate() - timedelta(days=5),
        )

        self.assertEqual(result['measurement_count'], 1)
        self.assertEqual(result['unit_results'][0]['statistics']['average'], 64.0)

    def test_metric_analytics_does_not_mutate_database_records(self):
        record = self.create_record(
            measurement_value=Decimal('72.50'),
            notes='Synthetic private note',
        )
        original = HealthRecord.objects.get(pk=record.pk)
        original_values = (
            original.measurement_value,
            original.notes,
            original.updated_at,
        )

        get_heart_rate_analytics(self.user)

        record.refresh_from_db()
        self.assertEqual(
            (
                record.measurement_value,
                record.notes,
                record.updated_at,
            ),
            original_values,
        )
