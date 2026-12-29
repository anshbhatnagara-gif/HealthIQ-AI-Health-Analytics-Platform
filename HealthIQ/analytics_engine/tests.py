from datetime import date, datetime, time, timedelta
from decimal import Decimal
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.core.exceptions import PermissionDenied, ValidationError
from django.db import connection
from django.test import TestCase
from django.test.utils import CaptureQueriesContext
from django.utils import timezone

from health_records.models import HealthRecord

from .services import (
    TrendThresholds,
    build_descriptive_summary,
    build_blood_glucose_chart,
    build_blood_pressure_chart,
    build_body_temperature_chart,
    build_heart_rate_chart,
    calculate_component_trend,
    get_blood_glucose_analytics,
    get_blood_pressure_analytics,
    get_body_temperature_analytics,
    get_heart_rate_analytics,
    get_user_health_insights,
    get_user_health_trends,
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

    def test_large_owner_dataframe_uses_one_query_and_excludes_other_user(self):
        now = timezone.now()
        own_records = [
            HealthRecord(
                user=self.user,
                record_type=HealthRecord.RecordType.HEART_RATE,
                recorded_at=now - timedelta(minutes=index),
                measurement_value=Decimal(str(70 + (index % 30))),
                unit=HealthRecord.Unit.BPM,
            )
            for index in range(1000)
        ]
        HealthRecord.objects.bulk_create(own_records)
        HealthRecord.objects.create(
            user=self.other_user,
            record_type=HealthRecord.RecordType.HEART_RATE,
            recorded_at=now,
            measurement_value=Decimal('75'),
            unit=HealthRecord.Unit.BPM,
        )

        with CaptureQueriesContext(connection) as queries:
            dataframe = get_user_records_dataframe(
                self.user,
                start_date=(now - timedelta(days=2)).date(),
                end_date=now.date(),
            )

        self.assertEqual(len(queries), 1)
        self.assertEqual(len(dataframe), 1000)
        self.assertEqual(set(dataframe['record_type']), {'heart_rate'})
        self.assertNotIn('notes', dataframe.columns)
        self.assertNotIn('user_id', dataframe.columns)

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

    def test_blood_pressure_chart_has_separate_chronological_traces(self):
        older = self.now - timedelta(days=2)
        newer = self.now - timedelta(days=1)
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            recorded_at=newer,
            systolic=140,
            diastolic=90,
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

        payload = build_blood_pressure_chart(self.user)
        figure = payload['figures'][0]['figure']
        traces = figure['data']

        self.assertEqual(payload['measurement_count'], 2)
        self.assertEqual([trace['name'] for trace in traces], ['Systolic', 'Diastolic'])
        self.assertEqual(traces[0]['y'], [120.0, 140.0])
        self.assertEqual(traces[1]['y'], [80.0, 90.0])
        self.assertEqual(figure['layout']['title']['text'], 'Blood Pressure Trend')
        self.assertEqual(
            figure['layout']['xaxis']['title']['text'],
            'Measurement date and time',
        )
        self.assertEqual(
            figure['layout']['yaxis']['title']['text'],
            'Blood pressure (mmHg)',
        )
        self.assertTrue(payload['figures'][0]['config']['responsive'])
        self.assertIn('mmHg', traces[0]['hovertemplate'])

    def test_heart_rate_chart_has_units_and_supports_single_measurement(self):
        self.create_record(measurement_value=Decimal('72.5'))

        payload = build_heart_rate_chart(self.user)
        figure = payload['figures'][0]['figure']

        self.assertEqual(payload['measurement_count'], 1)
        self.assertEqual(len(figure['data']), 1)
        self.assertEqual(figure['data'][0]['y'], [72.5])
        self.assertEqual(figure['layout']['title']['text'], 'Heart Rate Trend')
        self.assertEqual(figure['layout']['yaxis']['title']['text'], 'Heart rate (BPM)')
        self.assertIn('BPM', figure['data'][0]['hovertemplate'])
        json.dumps(payload, allow_nan=False)

    def test_blood_glucose_chart_has_mg_dl_labels_without_meal_inference(self):
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            measurement_value=Decimal('95.5'),
            unit=HealthRecord.Unit.MG_DL,
        )

        payload = build_blood_glucose_chart(self.user)
        figure = payload['figures'][0]['figure']

        self.assertEqual(payload['measurement_count'], 1)
        self.assertEqual(figure['layout']['title']['text'], 'Blood Glucose Trend')
        self.assertEqual(
            figure['layout']['yaxis']['title']['text'],
            'Blood glucose (mg/dL)',
        )
        self.assertEqual(figure['data'][0]['y'], [95.5])
        self.assertNotIn('fasting', json.dumps(payload).lower())
        self.assertNotIn('post-meal', json.dumps(payload).lower())

    def test_temperature_chart_creates_separate_unit_figures(self):
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            measurement_value=Decimal('36.5'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            measurement_value=Decimal('98.6'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )

        payload = build_body_temperature_chart(self.user)
        figures_by_unit = {
            entry['unit']: entry['figure']
            for entry in payload['figures']
        }

        self.assertEqual(payload['measurement_count'], 2)
        self.assertEqual(
            set(figures_by_unit),
            {HealthRecord.Unit.CELSIUS, HealthRecord.Unit.FAHRENHEIT},
        )
        self.assertEqual(
            figures_by_unit[HealthRecord.Unit.CELSIUS]['layout']['yaxis']['title']['text'],
            'Temperature (°C)',
        )
        self.assertEqual(
            figures_by_unit[HealthRecord.Unit.FAHRENHEIT]['layout']['yaxis']['title']['text'],
            'Temperature (°F)',
        )
        self.assertEqual(
            figures_by_unit[HealthRecord.Unit.CELSIUS]['data'][0]['y'],
            [36.5],
        )
        self.assertEqual(
            figures_by_unit[HealthRecord.Unit.FAHRENHEIT]['data'][0]['y'],
            [98.6],
        )
        json.dumps(payload, allow_nan=False)

    def test_empty_analytics_still_produces_valid_empty_figures(self):
        blood_pressure = build_blood_pressure_chart(self.user)
        heart_rate = build_heart_rate_chart(self.user)
        blood_glucose = build_blood_glucose_chart(self.user)
        temperature = build_body_temperature_chart(self.user)

        self.assertEqual(blood_pressure['measurement_count'], 0)
        self.assertEqual(
            [len(trace['x']) for trace in blood_pressure['figures'][0]['figure']['data']],
            [0, 0],
        )
        self.assertEqual(
            heart_rate['figures'][0]['figure']['data'][0]['x'],
            [],
        )
        self.assertEqual(
            blood_glucose['figures'][0]['figure']['data'][0]['x'],
            [],
        )
        self.assertEqual(temperature['measurement_count'], 0)
        self.assertEqual(temperature['figures'], [])
        for payload in (blood_pressure, heart_rate, blood_glucose, temperature):
            json.dumps(payload, allow_nan=False)

    def test_chart_services_filter_non_finite_and_missing_points(self):
        analytics = {
            'record_type': HealthRecord.RecordType.HEART_RATE,
            'measurement_count': 4,
            'unit_results': [{
                'unit': HealthRecord.Unit.BPM,
                'measurement_count': 4,
                'statistics': {},
                'trend': [
                    {
                        'recorded_at': self.now.isoformat(),
                        'unit': HealthRecord.Unit.BPM,
                        'value': 72,
                    },
                    {
                        'recorded_at': self.now.isoformat(),
                        'unit': HealthRecord.Unit.BPM,
                        'value': np.nan,
                    },
                    {
                        'recorded_at': self.now.isoformat(),
                        'unit': HealthRecord.Unit.BPM,
                        'value': np.inf,
                    },
                    {
                        'recorded_at': 'invalid timestamp',
                        'unit': HealthRecord.Unit.BPM,
                        'value': 80,
                    },
                ],
            }],
        }
        with patch(
            'analytics_engine.services.charts.get_heart_rate_analytics',
            return_value=analytics,
        ):
            payload = build_heart_rate_chart(self.user)

        self.assertEqual(payload['measurement_count'], 1)
        self.assertEqual(payload['figures'][0]['figure']['data'][0]['y'], [72.0])
        json.dumps(payload, allow_nan=False)

    def test_charts_use_user_scoped_metrics_and_exclude_private_data(self):
        self.create_record(
            measurement_value=Decimal('65'),
            notes='Owner private synthetic note',
        )
        self.create_record(
            user=self.other_user,
            measurement_value=Decimal('190'),
            notes='Other private synthetic note',
        )

        payload = build_heart_rate_chart(self.user)
        serialized = json.dumps(payload, allow_nan=False)
        figure_data = payload['figures'][0]['figure']['data'][0]

        self.assertEqual(payload['measurement_count'], 1)
        self.assertEqual(figure_data['y'], [65.0])
        self.assertNotIn('Owner private synthetic note', serialized)
        self.assertNotIn('Other private synthetic note', serialized)
        self.assertNotIn(self.user.email, serialized)
        self.assertNotIn(self.other_user.email, serialized)
        self.assertNotIn('record_id', serialized)
        self.assertNotIn('user_id', serialized)

    def test_chart_services_forward_date_filters_to_metric_services(self):
        in_range = self.now - timedelta(days=5)
        outside_range = self.now - timedelta(days=1)
        self.create_record(recorded_at=in_range, measurement_value=Decimal('64'))
        self.create_record(recorded_at=outside_range, measurement_value=Decimal('90'))

        payload = build_heart_rate_chart(
            self.user,
            start_date=timezone.localdate() - timedelta(days=5),
            end_date=timezone.localdate() - timedelta(days=5),
        )

        self.assertEqual(payload['measurement_count'], 1)
        self.assertEqual(payload['figures'][0]['figure']['data'][0]['y'], [64.0])


class HealthInsightsTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='insights-owner@example.test',
            password='Insights-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='insights-other@example.test',
            password='Insights-Test-Password-456!',
        )
        self.today = timezone.localdate()

    def create_record(
        self,
        record_type,
        day,
        *,
        user=None,
        value=Decimal('72'),
        systolic=120,
        diastolic=80,
        unit=None,
        notes='Private synthetic insight note',
    ):
        units = {
            HealthRecord.RecordType.BLOOD_PRESSURE: HealthRecord.Unit.MMHG,
            HealthRecord.RecordType.HEART_RATE: HealthRecord.Unit.BPM,
            HealthRecord.RecordType.BLOOD_GLUCOSE: HealthRecord.Unit.MG_DL,
            HealthRecord.RecordType.BODY_TEMPERATURE: HealthRecord.Unit.CELSIUS,
        }
        recorded_at = (
            timezone.now() - timedelta(minutes=1)
            if day == timezone.localdate()
            else timezone.make_aware(
                datetime.combine(day, time(12)),
                timezone.get_current_timezone(),
            )
        )
        fields = {
            'user': user or self.user,
            'record_type': record_type,
            'recorded_at': recorded_at,
            'unit': unit or units[record_type],
            'notes': notes,
        }
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            fields.update(
                systolic=systolic,
                diastolic=diastolic,
                measurement_value=None,
            )
        else:
            fields.update(
                systolic=None,
                diastolic=None,
                measurement_value=value,
            )
        return HealthRecord.objects.create(**fields)

    def get_series(self, insights, record_type, unit):
        return next(
            item
            for item in insights['series']
            if item['record_type'] == record_type and item['unit'] == unit
        )

    def get_item(self, items, record_type, unit):
        return next(
            item
            for item in items
            if item['record_type'] == record_type and item['unit'] == unit
        )

    def test_weekly_trends_keep_blood_pressure_components_separate(self):
        start_date = self.today - timedelta(days=self.today.weekday(), weeks=2)
        end_date = start_date + timedelta(days=13)
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            start_date,
            value=Decimal('60'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            start_date + timedelta(days=6),
            value=Decimal('80'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            start_date + timedelta(days=7),
            value=Decimal('100'),
        )
        self.create_record(
            HealthRecord.RecordType.BLOOD_PRESSURE,
            start_date,
            systolic=120,
            diastolic=80,
        )
        self.create_record(
            HealthRecord.RecordType.BLOOD_PRESSURE,
            start_date + timedelta(days=7),
            systolic=130,
            diastolic=90,
        )
        self.create_record(
            HealthRecord.RecordType.BLOOD_GLUCOSE,
            start_date + timedelta(days=2),
            value=Decimal('105'),
        )

        insights = get_user_health_insights(
            self.user,
            start_date=start_date,
            end_date=end_date,
            period='week',
        )
        heart_rate = self.get_series(
            insights,
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )
        blood_pressure = self.get_series(
            insights,
            HealthRecord.RecordType.BLOOD_PRESSURE,
            HealthRecord.Unit.MMHG,
        )
        blood_glucose = self.get_series(
            insights,
            HealthRecord.RecordType.BLOOD_GLUCOSE,
            HealthRecord.Unit.MG_DL,
        )
        heart_summary = self.get_item(
            insights['trend_summaries'],
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )

        self.assertEqual([point['measurement_count'] for point in heart_rate['points']], [2, 1])
        self.assertEqual(heart_rate['points'][0]['statistics']['average'], 70.0)
        self.assertEqual(blood_pressure['points'][0]['statistics']['average_systolic'], 120.0)
        self.assertEqual(blood_pressure['points'][1]['statistics']['average_diastolic'], 90.0)
        self.assertEqual(blood_glucose['points'][0]['statistics']['average'], 105.0)
        self.assertEqual(heart_summary['first']['value'], 60.0)
        self.assertEqual(heart_summary['last']['value'], 100.0)
        self.assertEqual(heart_summary['absolute_change']['value'], 40.0)

    def test_monthly_trends_keep_temperature_units_separate(self):
        current_month = self.today.replace(day=1)
        start_date = current_month.replace(
            year=current_month.year - 1 if current_month.month == 1 else current_month.year,
            month=12 if current_month.month == 1 else current_month.month - 1,
        )
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            start_date,
            value=Decimal('36.5'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            self.today,
            value=Decimal('98.6'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )

        insights = get_user_health_insights(
            self.user,
            start_date=start_date,
            end_date=self.today,
            period='month',
        )
        celsius = self.get_series(
            insights,
            HealthRecord.RecordType.BODY_TEMPERATURE,
            HealthRecord.Unit.CELSIUS,
        )
        fahrenheit = self.get_series(
            insights,
            HealthRecord.RecordType.BODY_TEMPERATURE,
            HealthRecord.Unit.FAHRENHEIT,
        )

        self.assertEqual(celsius['points'][0]['statistics']['average'], 36.5)
        self.assertEqual(celsius['points'][-1]['measurement_count'], 0)
        self.assertEqual(fahrenheit['points'][0]['measurement_count'], 0)
        self.assertEqual(fahrenheit['points'][-1]['statistics']['average'], 98.6)

    def test_previous_period_comparison_and_recording_cadence(self):
        start_date = self.today - timedelta(days=3)
        end_date = self.today - timedelta(days=2)
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            start_date - timedelta(days=1),
            value=Decimal('60'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            start_date,
            value=Decimal('80'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            start_date + timedelta(days=1),
            value=Decimal('100'),
        )

        insights = get_user_health_insights(
            self.user,
            start_date=start_date,
            end_date=end_date,
        )
        comparison = self.get_item(
            insights['comparisons'],
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )
        consistency = self.get_item(
            insights['consistency'],
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )

        self.assertEqual(comparison['current']['measurement_count'], 2)
        self.assertEqual(comparison['previous']['measurement_count'], 1)
        self.assertEqual(comparison['measurement_count_change'], 1)
        self.assertEqual(comparison['statistic_rows'][0]['change'], 30.0)
        self.assertEqual(consistency['measurement_count'], 2)
        self.assertEqual(consistency['active_days'], 2)
        self.assertEqual(consistency['median_gap_days'], 1.0)

    def test_empty_and_single_record_histories_are_explicit(self):
        start_date = self.today - timedelta(days=5)
        empty = get_user_health_insights(
            self.user,
            start_date=start_date,
            end_date=self.today,
            period='week',
        )
        empty_series = self.get_series(
            empty,
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )
        empty_consistency = self.get_item(
            empty['consistency'],
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )
        self.assertFalse(empty_series['has_measurements'])
        self.assertTrue(all(point['measurement_count'] == 0 for point in empty_series['points']))
        self.assertEqual(empty_consistency['active_days'], 0)
        self.assertIsNone(empty_consistency['median_gap_days'])

        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.today - timedelta(days=1),
            value=Decimal('72'),
        )
        single = get_user_health_insights(
            self.user,
            start_date=start_date,
            end_date=self.today,
        )
        single_consistency = self.get_item(
            single['consistency'],
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )
        self.assertEqual(single_consistency['measurement_count'], 1)
        self.assertIsNone(single_consistency['median_gap_days'])
        heart_rate_comparison = self.get_item(
            single['comparisons'],
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )
        self.assertEqual(heart_rate_comparison['previous']['measurement_count'], 0)
        self.assertIsNone(heart_rate_comparison['statistic_rows'][0]['change'])

    def test_user_isolation_and_output_exclude_private_identifiers(self):
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.today - timedelta(days=1),
            value=Decimal('65'),
            notes='Owner-only synthetic note',
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.today - timedelta(days=1),
            user=self.other_user,
            value=Decimal('190'),
            notes='Other-owner synthetic note',
        )

        insights = get_user_health_insights(
            self.user,
            start_date=self.today - timedelta(days=7),
            end_date=self.today,
        )
        serialized = json.dumps(insights, allow_nan=False)
        heart_rate = self.get_series(
            insights,
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )

        self.assertEqual(sum(p['measurement_count'] for p in heart_rate['points']), 1)
        self.assertNotIn('Owner-only synthetic note', serialized)
        self.assertNotIn('Other-owner synthetic note', serialized)
        self.assertNotIn(self.user.email, serialized)
        self.assertNotIn(self.other_user.email, serialized)
        self.assertNotIn('record_id', serialized)
        self.assertNotIn('user_id', serialized)

    def test_invalid_period_dates_and_anonymous_access_are_rejected(self):
        with self.assertRaises(ValidationError):
            get_user_health_insights(
                self.user,
                start_date=self.today,
                end_date=self.today,
                period='decade',
            )
        with self.assertRaises(ValidationError):
            get_user_health_insights(
                self.user,
                start_date=self.today,
                end_date=self.today - timedelta(days=1),
            )
        with self.assertRaises(PermissionDenied):
            get_user_health_insights(
                AnonymousUser(),
                start_date=self.today,
                end_date=self.today,
            )
        with self.assertRaises(ValidationError):
            get_user_health_insights(
                self.user,
                start_date=date.min,
                end_date=date.min,
            )

    def test_non_finite_measurements_are_ignored_without_mutating_input(self):
        dataframe = pd.DataFrame(
            [
                {
                    'record_id': 1,
                    'record_type': HealthRecord.RecordType.HEART_RATE,
                    'recorded_at': pd.Timestamp(timezone.now()),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': np.inf,
                    'unit': HealthRecord.Unit.BPM,
                },
                {
                    'record_id': 2,
                    'record_type': HealthRecord.RecordType.HEART_RATE,
                    'recorded_at': pd.Timestamp(timezone.now()),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': np.nan,
                    'unit': HealthRecord.Unit.BPM,
                },
            ],
            columns=DATAFRAME_COLUMNS,
        )
        original = dataframe.copy(deep=True)
        with patch(
            'analytics_engine.services.insights.get_user_records_dataframe',
            return_value=dataframe,
        ):
            insights = get_user_health_insights(
                self.user,
                start_date=self.today - timedelta(days=1),
                end_date=self.today,
            )

        heart_rate = self.get_series(
            insights,
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )
        self.assertEqual(sum(p['measurement_count'] for p in heart_rate['points']), 0)
        pd.testing.assert_frame_equal(dataframe, original)


class HealthTrendsEngineTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='trends-owner@example.test',
            password='Trends-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='trends-other@example.test',
            password='Trends-Test-Password-456!',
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
        notes='Private synthetic trend note',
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

    def get_metric(self, trends, record_type, unit):
        return next(
            item
            for item in trends['metrics']
            if item['record_type'] == record_type and item['unit'] == unit
        )

    def test_empty_single_and_two_point_histories_return_insufficient_data(self):
        empty_trends = get_user_health_trends(self.user)
        heart_rate_empty = self.get_metric(
            empty_trends,
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )['components']['value']
        self.assertEqual(heart_rate_empty['measurement_count'], 0)
        self.assertEqual(heart_rate_empty['direction'], 'insufficient_data')
        self.assertIsNone(heart_rate_empty['first_value'])
        self.assertIsNone(heart_rate_empty['latest_value'])
        self.assertIsNone(heart_rate_empty['absolute_change'])
        self.assertIsNone(heart_rate_empty['percentage_change'])
        self.assertIsNone(heart_rate_empty['slope_per_day'])
        self.assertEqual(heart_rate_empty['rolling_average'], [])
        self.assertIsNone(heart_rate_empty['standard_deviation'])

        self.create_record(
            recorded_at=self.now - timedelta(days=2),
            measurement_value=Decimal('70'),
        )
        one_point = self.get_metric(
            get_user_health_trends(self.user),
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )['components']['value']
        self.assertEqual(one_point['measurement_count'], 1)
        self.assertEqual(one_point['direction'], 'insufficient_data')
        self.assertEqual(one_point['first_value'], 70.0)
        self.assertEqual(one_point['latest_value'], 70.0)
        self.assertIsNone(one_point['absolute_change'])
        self.assertIsNone(one_point['slope_per_day'])
        self.assertIsNone(one_point['standard_deviation'])
        self.assertEqual(one_point['latest_rolling_average'], 70.0)

        self.create_record(
            recorded_at=self.now - timedelta(days=1),
            measurement_value=Decimal('84'),
        )
        two_points = self.get_metric(
            get_user_health_trends(self.user),
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )['components']['value']
        self.assertEqual(two_points['measurement_count'], 2)
        self.assertEqual(two_points['direction'], 'insufficient_data')
        self.assertEqual(two_points['absolute_change'], 14.0)
        self.assertEqual(two_points['percentage_change'], 20.0)
        self.assertEqual(two_points['slope_per_day'], 14.0)

    def test_increasing_decreasing_and_stable_sequences_with_slope_and_rolling_average(self):
        # Increasing heart rate: 60, 70, 80, 90 over 3 days -> slope = +10/day
        for day_offset, value in ((4, 60), (3, 70), (2, 80), (1, 90)):
            self.create_record(
                recorded_at=self.now - timedelta(days=day_offset),
                measurement_value=Decimal(str(value)),
            )
        # Decreasing glucose: 140, 120, 100 over 2 days -> slope = -20/day
        for day_offset, value in ((3, 140), (2, 120), (1, 100)):
            self.create_record(
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                recorded_at=self.now - timedelta(days=day_offset),
                measurement_value=Decimal(str(value)),
                unit=HealthRecord.Unit.MG_DL,
            )
        # Stable temperature in Celsius: 36.5, 36.52, 36.49, 36.51 over 3 days
        for day_offset, value in ((4, '36.50'), (3, '36.52'), (2, '36.49'), (1, '36.51')):
            self.create_record(
                record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
                recorded_at=self.now - timedelta(days=day_offset),
                measurement_value=Decimal(value),
                unit=HealthRecord.Unit.CELSIUS,
            )

        trends = get_user_health_trends(
            self.user,
            thresholds=TrendThresholds(minimum_points=3, rolling_window=3),
        )
        hr = self.get_metric(
            trends, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM
        )['components']['value']
        gluc = self.get_metric(
            trends, HealthRecord.RecordType.BLOOD_GLUCOSE, HealthRecord.Unit.MG_DL
        )['components']['value']
        temp_c = self.get_metric(
            trends, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS
        )['components']['value']

        self.assertEqual(hr['direction'], 'increasing')
        self.assertEqual(hr['first_value'], 60.0)
        self.assertEqual(hr['latest_value'], 90.0)
        self.assertEqual(hr['absolute_change'], 30.0)
        self.assertEqual(hr['percentage_change'], 50.0)
        self.assertEqual(hr['slope_per_day'], 10.0)
        self.assertEqual(
            [pt['rolling_average'] for pt in hr['rolling_average']],
            [60.0, 65.0, 70.0, 80.0],
        )
        self.assertEqual(hr['latest_rolling_average'], 80.0)
        self.assertAlmostEqual(hr['standard_deviation'], 12.9099, places=3)
        self.assertEqual(hr['variability']['range'], 30.0)

        self.assertEqual(gluc['direction'], 'decreasing')
        self.assertEqual(gluc['absolute_change'], -40.0)
        self.assertEqual(gluc['slope_per_day'], -20.0)

        self.assertEqual(temp_c['direction'], 'stable')

    def test_zero_baseline_percentage_change_protection(self):
        dataframe = pd.DataFrame(
            [
                {
                    'record_id': 1,
                    'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=2)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 0.0,
                    'unit': HealthRecord.Unit.CELSIUS,
                },
                {
                    'record_id': 2,
                    'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=1)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 5.0,
                    'unit': HealthRecord.Unit.CELSIUS,
                },
                {
                    'record_id': 3,
                    'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
                    'recorded_at': pd.Timestamp(self.now),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 10.0,
                    'unit': HealthRecord.Unit.CELSIUS,
                },
            ],
            columns=DATAFRAME_COLUMNS,
        )
        trend = calculate_component_trend(
            dataframe,
            value_column='measurement_value',
            component_name='value',
        )
        self.assertEqual(trend['direction'], 'increasing')
        self.assertEqual(trend['first_value'], 0.0)
        self.assertEqual(trend['latest_value'], 10.0)
        self.assertEqual(trend['absolute_change'], 10.0)
        self.assertIsNone(trend['percentage_change'])
        self.assertEqual(trend['slope_per_day'], 5.0)
        json.dumps(trend, allow_nan=False)

    def test_duplicate_timestamps_are_handled_deterministically(self):
        same_instant = self.now - timedelta(days=1)
        for val in (Decimal('68'), Decimal('72'), Decimal('76')):
            self.create_record(recorded_at=same_instant, measurement_value=val)

        trends = get_user_health_trends(self.user)
        hr = self.get_metric(
            trends, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM
        )['components']['value']
        self.assertEqual(hr['measurement_count'], 3)
        self.assertEqual(hr['slope_per_day'], 0.0)
        self.assertEqual(hr['direction'], 'stable')
        self.assertEqual(hr['latest_rolling_average'], 72.0)

    def test_blood_pressure_components_and_incompatible_units_stay_separate(self):
        for day_offset, sys_val, dia_val in ((3, 120, 90), (2, 130, 85), (1, 140, 80)):
            self.create_record(
                record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
                recorded_at=self.now - timedelta(days=day_offset),
                systolic=sys_val,
                diastolic=dia_val,
                measurement_value=None,
                unit=HealthRecord.Unit.MMHG,
            )
        for day_offset, val in ((3, '36.5'), (2, '37.0'), (1, '37.5')):
            self.create_record(
                record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
                recorded_at=self.now - timedelta(days=day_offset),
                measurement_value=Decimal(val),
                unit=HealthRecord.Unit.CELSIUS,
            )
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=self.now - timedelta(days=1),
            measurement_value=Decimal('98.6'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )

        trends = get_user_health_trends(self.user)
        bp = self.get_metric(
            trends, HealthRecord.RecordType.BLOOD_PRESSURE, HealthRecord.Unit.MMHG
        )
        self.assertEqual(bp['components']['systolic']['direction'], 'increasing')
        self.assertEqual(bp['components']['systolic']['slope_per_day'], 10.0)
        self.assertEqual(bp['components']['diastolic']['direction'], 'decreasing')
        self.assertEqual(bp['components']['diastolic']['slope_per_day'], -5.0)

        temp_c = self.get_metric(
            trends, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS
        )['components']['value']
        temp_f = self.get_metric(
            trends, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.FAHRENHEIT
        )['components']['value']
        self.assertEqual(temp_c['measurement_count'], 3)
        self.assertEqual(temp_c['direction'], 'increasing')
        self.assertEqual(temp_f['measurement_count'], 1)
        self.assertEqual(temp_f['direction'], 'insufficient_data')

    def test_nan_and_infinity_values_are_filtered_out(self):
        dataframe = pd.DataFrame(
            [
                {
                    'record_id': 1,
                    'record_type': HealthRecord.RecordType.HEART_RATE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=4)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 60.0,
                    'unit': HealthRecord.Unit.BPM,
                },
                {
                    'record_id': 2,
                    'record_type': HealthRecord.RecordType.HEART_RATE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=3)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': np.nan,
                    'unit': HealthRecord.Unit.BPM,
                },
                {
                    'record_id': 3,
                    'record_type': HealthRecord.RecordType.HEART_RATE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=2)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': np.inf,
                    'unit': HealthRecord.Unit.BPM,
                },
                {
                    'record_id': 4,
                    'record_type': HealthRecord.RecordType.HEART_RATE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=1)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 80.0,
                    'unit': HealthRecord.Unit.BPM,
                },
            ],
            columns=DATAFRAME_COLUMNS,
        )
        trend = calculate_component_trend(
            dataframe,
            value_column='measurement_value',
            component_name='value',
        )
        self.assertEqual(trend['measurement_count'], 2)
        self.assertEqual(trend['direction'], 'insufficient_data')
        self.assertEqual(trend['first_value'], 60.0)
        self.assertEqual(trend['latest_value'], 80.0)
        json.dumps(trend, allow_nan=False)

    def test_owner_isolation_immutability_and_no_private_or_clinical_claims(self):
        rec = self.create_record(
            recorded_at=self.now - timedelta(days=3),
            measurement_value=Decimal('65'),
            notes='Owner private trend note',
        )
        self.create_record(
            recorded_at=self.now - timedelta(days=2),
            measurement_value=Decimal('70'),
            notes='Owner private trend note 2',
        )
        self.create_record(
            recorded_at=self.now - timedelta(days=1),
            measurement_value=Decimal('75'),
            notes='Owner private trend note 3',
        )
        self.create_record(
            user=self.other_user,
            recorded_at=self.now - timedelta(days=1),
            measurement_value=Decimal('195'),
            notes='Other private trend note',
        )

        before = (rec.measurement_value, rec.notes, rec.updated_at)
        trends = get_user_health_trends(self.user)
        rec.refresh_from_db()
        self.assertEqual((rec.measurement_value, rec.notes, rec.updated_at), before)

        serialized = json.dumps(trends, allow_nan=False)
        self.assertNotIn('Owner private trend note', serialized)
        self.assertNotIn('Other private trend note', serialized)
        self.assertNotIn(self.user.email, serialized)
        self.assertNotIn(self.other_user.email, serialized)
        self.assertNotIn('user_id', serialized)
        self.assertNotIn('record_id', serialized)
        self.assertIn('not medical advice', trends['disclaimer'].casefold())

        with self.assertRaises(PermissionDenied):
            get_user_health_trends(AnonymousUser())

        with self.assertRaises(ValidationError):
            TrendThresholds(minimum_points=1)
        with self.assertRaises(ValidationError):
            TrendThresholds(rolling_window=0)

    def test_chart_rolling_average_overlay_appears_only_with_enough_points(self):
        # 2 points -> no overlay
        self.create_record(
            recorded_at=self.now - timedelta(days=2),
            measurement_value=Decimal('60'),
        )
        self.create_record(
            recorded_at=self.now - timedelta(days=1),
            measurement_value=Decimal('70'),
        )
        two_point_fig = build_heart_rate_chart(self.user)['figures'][0]['figure']
        self.assertEqual(len(two_point_fig['data']), 1)

        # 3 points -> rolling average overlay added
        self.create_record(
            recorded_at=self.now - timedelta(hours=1),
            measurement_value=Decimal('80'),
        )
        three_point_fig = build_heart_rate_chart(self.user)['figures'][0]['figure']
        self.assertEqual(len(three_point_fig['data']), 2)
        self.assertIn('3-point avg', three_point_fig['data'][1]['name'])
        self.assertEqual(three_point_fig['data'][1]['y'], [60.0, 65.0, 70.0])

        # Blood pressure with 3 points -> 2 raw + 2 overlay traces
        for day_offset, sys_val, dia_val in ((3, 120, 80), (2, 130, 85), (1, 140, 90)):
            self.create_record(
                record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
                recorded_at=self.now - timedelta(days=day_offset),
                systolic=sys_val,
                diastolic=dia_val,
                measurement_value=None,
                unit=HealthRecord.Unit.MMHG,
            )
        bp_fig = build_blood_pressure_chart(self.user)['figures'][0]['figure']
        self.assertEqual(len(bp_fig['data']), 4)
        self.assertEqual(
            [t['name'] for t in bp_fig['data']],
            ['Systolic', 'Systolic (3-point avg)', 'Diastolic', 'Diastolic (3-point avg)'],
        )

    def test_rolling_window_larger_than_data_and_equal_to_one(self):
        for day_offset, value in ((3, 60), (2, 75), (1, 90)):
            self.create_record(
                recorded_at=self.now - timedelta(days=day_offset),
                measurement_value=Decimal(str(value)),
            )

        large_window = self.get_metric(
            get_user_health_trends(self.user, thresholds=TrendThresholds(rolling_window=10)),
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )['components']['value']
        self.assertEqual(
            [pt['window_size'] for pt in large_window['rolling_average']],
            [1, 2, 3],
        )
        self.assertEqual(
            [pt['rolling_average'] for pt in large_window['rolling_average']],
            [60.0, 67.5, 75.0],
        )

        unit_window = self.get_metric(
            get_user_health_trends(self.user, thresholds=TrendThresholds(rolling_window=1)),
            HealthRecord.RecordType.HEART_RATE,
            HealthRecord.Unit.BPM,
        )['components']['value']
        self.assertEqual(
            [pt['window_size'] for pt in unit_window['rolling_average']],
            [1, 1, 1],
        )
        self.assertEqual(
            [pt['rolling_average'] for pt in unit_window['rolling_average']],
            [60.0, 75.0, 90.0],
        )

    def test_invalid_and_nan_threshold_validation(self):
        for kwargs in (
            {'stable_slope_threshold': -0.1},
            {'stable_slope_threshold': float('nan')},
            {'stable_slope_threshold': float('inf')},
            {'stable_relative_change_threshold': -0.01},
            {'stable_relative_change_threshold': float('nan')},
            {'stable_relative_change_threshold': float('inf')},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValidationError):
                    TrendThresholds(**kwargs)

    def test_record_type_and_combined_date_filtering_for_bp_and_temperature(self):
        in_range_day = timezone.localdate() - timedelta(days=3)
        outside_day = timezone.localdate() - timedelta(days=10)
        tz = timezone.get_current_timezone()

        for offset, sys_val, dia_val in ((0, 120, 80), (1, 128, 84), (2, 136, 88)):
            ts = timezone.make_aware(
                datetime.combine(in_range_day + timedelta(days=offset), time(12)),
                tz,
            )
            self.create_record(
                record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
                recorded_at=ts,
                systolic=sys_val,
                diastolic=dia_val,
                measurement_value=None,
                unit=HealthRecord.Unit.MMHG,
            )
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            recorded_at=timezone.make_aware(datetime.combine(outside_day, time(12)), tz),
            systolic=180,
            diastolic=110,
            measurement_value=None,
            unit=HealthRecord.Unit.MMHG,
        )
        for offset, temp_val in ((0, '36.5'), (1, '36.8'), (2, '37.1')):
            ts = timezone.make_aware(
                datetime.combine(in_range_day + timedelta(days=offset), time(12)),
                tz,
            )
            self.create_record(
                record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
                recorded_at=ts,
                measurement_value=Decimal(temp_val),
                unit=HealthRecord.Unit.CELSIUS,
            )
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=timezone.make_aware(datetime.combine(outside_day, time(12)), tz),
            measurement_value=Decimal('39.5'),
            unit=HealthRecord.Unit.CELSIUS,
        )

        # record_type filtering returns only the requested metric group
        bp_only = get_user_health_trends(
            self.user,
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            start_date=in_range_day,
            end_date=in_range_day + timedelta(days=2),
        )
        self.assertEqual(len(bp_only['metrics']), 1)
        self.assertEqual(bp_only['metrics'][0]['record_type'], HealthRecord.RecordType.BLOOD_PRESSURE)
        self.assertEqual(bp_only['metrics'][0]['measurement_count'], 3)
        self.assertEqual(bp_only['metrics'][0]['components']['systolic']['first_value'], 120.0)
        self.assertEqual(bp_only['metrics'][0]['components']['systolic']['latest_value'], 136.0)

        temp_only = get_user_health_trends(
            self.user,
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            start_date=in_range_day,
            end_date=in_range_day + timedelta(days=2),
        )
        self.assertEqual(len(temp_only['metrics']), 2)  # °C and °F separated
        temp_c = self.get_metric(
            temp_only, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS
        )['components']['value']
        self.assertEqual(temp_c['measurement_count'], 3)
        self.assertEqual(temp_c['first_value'], 36.5)
        self.assertEqual(temp_c['latest_value'], 37.1)

    def test_coefficient_of_variation_is_none_when_mean_is_zero(self):
        dataframe = pd.DataFrame(
            [
                {
                    'record_id': 1,
                    'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=2)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': -2.0,
                    'unit': HealthRecord.Unit.CELSIUS,
                },
                {
                    'record_id': 2,
                    'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
                    'recorded_at': pd.Timestamp(self.now - timedelta(days=1)),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 0.0,
                    'unit': HealthRecord.Unit.CELSIUS,
                },
                {
                    'record_id': 3,
                    'record_type': HealthRecord.RecordType.BODY_TEMPERATURE,
                    'recorded_at': pd.Timestamp(self.now),
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 2.0,
                    'unit': HealthRecord.Unit.CELSIUS,
                },
            ],
            columns=DATAFRAME_COLUMNS,
        )
        trend = calculate_component_trend(
            dataframe,
            value_column='measurement_value',
            component_name='value',
        )
        self.assertEqual(trend['measurement_count'], 3)
        self.assertEqual(trend['variability']['standard_deviation'], 2.0)
        self.assertIsNone(trend['variability']['coefficient_of_variation'])
        json.dumps(trend, allow_nan=False)


class Phase72AFoundationsTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='phase72a-owner@example.test',
            password='Phase72A-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='phase72a-other@example.test',
            password='Phase72A-Test-Password-456!',
        )
        self.today = timezone.localdate()
        self.tz = timezone.get_current_timezone()

    def create_record(
        self,
        *,
        user=None,
        record_type=HealthRecord.RecordType.HEART_RATE,
        day=None,
        hour=10,
        systolic=None,
        diastolic=None,
        measurement_value=Decimal('72'),
        unit=HealthRecord.Unit.BPM,
        notes='Synthetic private note',
    ):
        target_day = day or (self.today - timedelta(days=1))
        recorded_at = timezone.make_aware(
            datetime.combine(target_day, time(hour, 0)),
            self.tz,
        )
        return HealthRecord.objects.create(
            user=user or self.user,
            record_type=record_type,
            recorded_at=recorded_at,
            systolic=systolic,
            diastolic=diastolic,
            measurement_value=measurement_value,
            unit=unit,
            notes=notes,
        )

    def test_descriptive_summary_extended_statistics_and_backward_compatibility(self):
        from .services import compute_series_statistics

        values = [60, 70, 80, 90, 100]
        for offset, value in enumerate(values):
            self.create_record(
                day=self.today - timedelta(days=5 - offset),
                measurement_value=Decimal(str(value)),
            )
        for offset, sys_val, dia_val in ((3, 110, 70), (2, 120, 80), (1, 130, 90)):
            self.create_record(
                record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
                day=self.today - timedelta(days=offset),
                systolic=sys_val,
                diastolic=dia_val,
                measurement_value=None,
                unit=HealthRecord.Unit.MMHG,
            )

        dataframe = get_user_records_dataframe(self.user)
        summaries = {
            (item['record_type'], item['unit']): item
            for item in build_descriptive_summary(dataframe)
        }
        hr = summaries[(HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)]
        self.assertEqual(hr['count'], 5)
        self.assertEqual(hr['mean'], 80.0)
        self.assertEqual(hr['median'], 80.0)
        self.assertEqual(hr['min'], 60.0)
        self.assertEqual(hr['max'], 100.0)
        self.assertEqual(hr['range'], 40.0)
        self.assertEqual(hr['p25'], 70.0)
        self.assertEqual(hr['p75'], 90.0)
        self.assertEqual(hr['p90'], 96.0)
        self.assertEqual(hr['iqr'], 20.0)
        self.assertAlmostEqual(hr['variance'], 250.0, places=6)
        self.assertAlmostEqual(hr['std'], np.sqrt(250.0), places=6)
        self.assertAlmostEqual(
            hr['coefficient_of_variation'],
            (np.sqrt(250.0) / 80.0) * 100.0,
            places=6,
        )

        bp = summaries[(HealthRecord.RecordType.BLOOD_PRESSURE, HealthRecord.Unit.MMHG)]
        self.assertEqual(bp['mean_systolic'], 120.0)
        self.assertEqual(bp['median_systolic'], 120.0)
        self.assertEqual(bp['range_systolic'], 20.0)
        self.assertEqual(bp['p25_systolic'], 115.0)
        self.assertEqual(bp['p75_systolic'], 125.0)
        self.assertEqual(bp['p90_systolic'], 128.0)
        self.assertEqual(bp['iqr_systolic'], 10.0)
        self.assertAlmostEqual(bp['variance_systolic'], 100.0, places=6)
        self.assertAlmostEqual(bp['std_systolic'], 10.0, places=6)
        self.assertAlmostEqual(bp['std_diastolic'], 10.0, places=6)
        self.assertAlmostEqual(
            bp['coefficient_of_variation_diastolic'],
            (10.0 / 80.0) * 100.0,
            places=6,
        )

        # Direct helper handles NaN, infinity, empty, single-record, and zero-mean safely
        self.assertEqual(compute_series_statistics(np.array([np.nan, np.inf]))['count'], 0)
        single = compute_series_statistics(np.array([42.0]))
        self.assertEqual(single['count'], 1)
        self.assertEqual(single['iqr'], 0.0)
        self.assertIsNone(single['std'])
        self.assertIsNone(single['variance'])
        self.assertIsNone(single['coefficient_of_variation'])

        zero_mean = compute_series_statistics(np.array([-2.0, 0.0, 2.0, np.nan, -np.inf]))
        self.assertEqual(zero_mean['count'], 3)
        self.assertEqual(zero_mean['mean'], 0.0)
        self.assertEqual(zero_mean['std'], 2.0)
        self.assertEqual(zero_mean['variance'], 4.0)
        self.assertIsNone(zero_mean['coefficient_of_variation'])

    def test_supplied_dataframe_validation_isolation_and_zero_extra_queries(self):
        from .services import filter_records_dataframe, validate_records_dataframe

        in_day = self.today - timedelta(days=3)
        out_day = self.today - timedelta(days=1)
        self.create_record(day=in_day, measurement_value=Decimal('66'))
        self.create_record(day=out_day, measurement_value=Decimal('88'))
        self.create_record(
            user=self.other_user,
            day=in_day,
            measurement_value=Decimal('199'),
            notes='Other user secret',
        )

        with self.assertRaises(TypeError):
            validate_records_dataframe([{'record_type': 'heart_rate'}])
        with self.assertRaises(ValidationError):
            validate_records_dataframe(pd.DataFrame(columns=['record_type']))
        with self.assertRaises(ValidationError):
            filter_records_dataframe(
                pd.DataFrame(columns=DATAFRAME_COLUMNS),
                start_date=out_day,
                end_date=in_day,
            )

        shared_df = get_user_records_dataframe(self.user)
        noisy_df = shared_df.copy()
        noisy_df['notes'] = 'Must be stripped'
        noisy_df['user_id'] = 999
        cleaned = validate_records_dataframe(noisy_df)
        self.assertEqual(tuple(cleaned.columns), DATAFRAME_COLUMNS)
        self.assertNotIn('notes', cleaned.columns)
        self.assertNotIn('user_id', cleaned.columns)

        # Anonymous access still denied even when dataframe is supplied
        with self.assertRaises(PermissionDenied):
            get_heart_rate_analytics(AnonymousUser(), dataframe=shared_df)
        with self.assertRaises(PermissionDenied):
            build_heart_rate_chart(AnonymousUser(), dataframe=shared_df)
        with self.assertRaises(PermissionDenied):
            get_user_health_insights(AnonymousUser(), dataframe=shared_df)
        with self.assertRaises(PermissionDenied):
            get_user_health_trends(AnonymousUser(), dataframe=shared_df)

        # Pre-fetched dataframe produces identical outputs with 0 additional SQL queries
        expected_metric = get_heart_rate_analytics(
            self.user, start_date=in_day, end_date=in_day,
        )
        expected_chart = build_heart_rate_chart(
            self.user, start_date=in_day, end_date=in_day,
        )
        expected_insights = get_user_health_insights(
            self.user, start_date=in_day, end_date=in_day, period='week',
        )
        expected_trends = get_user_health_trends(
            self.user, start_date=in_day, end_date=in_day,
        )

        with self.assertNumQueries(0):
            actual_metric = get_heart_rate_analytics(
                self.user, start_date=in_day, end_date=in_day, dataframe=noisy_df,
            )
            actual_chart = build_heart_rate_chart(
                self.user, start_date=in_day, end_date=in_day, dataframe=noisy_df,
            )
            actual_insights = get_user_health_insights(
                self.user,
                start_date=in_day,
                end_date=in_day,
                period='week',
                dataframe=noisy_df,
            )
            actual_trends = get_user_health_trends(
                self.user, start_date=in_day, end_date=in_day, dataframe=noisy_df,
            )

        self.assertEqual(actual_metric, expected_metric)
        self.assertEqual(actual_chart, expected_chart)
        self.assertEqual(actual_insights, expected_insights)
        self.assertEqual(actual_trends, expected_trends)

    def test_previous_period_percentage_change_and_zero_baseline_guard(self):
        start_date = self.today - timedelta(days=3)
        end_date = self.today - timedelta(days=2)

        # Heart rate: previous avg 80 -> current avg 100 (+25.0%)
        self.create_record(day=start_date - timedelta(days=1), measurement_value=Decimal('80'))
        self.create_record(day=start_date, measurement_value=Decimal('100'))

        # Temperature °C: previous avg 0.0 -> current avg 2.0 (percentage_change must be None)
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            day=start_date - timedelta(days=1),
            measurement_value=Decimal('0.00'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            day=start_date,
            measurement_value=Decimal('2.00'),
            unit=HealthRecord.Unit.CELSIUS,
        )

        # Glucose: only in current period (no previous -> change and percentage_change None)
        self.create_record(
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            day=start_date,
            measurement_value=Decimal('110'),
            unit=HealthRecord.Unit.MG_DL,
        )

        insights = get_user_health_insights(
            self.user,
            start_date=start_date,
            end_date=end_date,
        )
        by_key = {
            (c['record_type'], c['unit']): c
            for c in insights['comparisons']
        }

        hr_avg = by_key[(HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)]['statistic_rows'][0]
        self.assertEqual(hr_avg['change'], 20.0)
        self.assertEqual(hr_avg['percentage_change'], 25.0)

        temp_avg = by_key[(HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS)]['statistic_rows'][0]
        self.assertEqual(temp_avg['change'], 2.0)
        self.assertIsNone(temp_avg['percentage_change'])

        glucose_avg = by_key[(HealthRecord.RecordType.BLOOD_GLUCOSE, HealthRecord.Unit.MG_DL)]['statistic_rows'][0]
        self.assertIsNone(glucose_avg['change'])
        self.assertIsNone(glucose_avg['percentage_change'])

    def test_chart_rolling_average_matches_trends_service_exactly(self):
        for offset, value in ((4, 60), (3, 75), (2, 81), (1, 93)):
            self.create_record(
                day=self.today - timedelta(days=offset),
                measurement_value=Decimal(str(value)),
            )

        dataframe = get_user_records_dataframe(self.user)
        chart_payload = build_heart_rate_chart(self.user, dataframe=dataframe)
        trends_payload = get_user_health_trends(self.user, dataframe=dataframe)

        hr_trend = next(
            metric for metric in trends_payload['metrics']
            if metric['record_type'] == HealthRecord.RecordType.HEART_RATE
        )
        expected_rolling = [
            pt['rolling_average'] for pt in hr_trend['components']['value']['rolling_average']
        ]
        overlay_trace = chart_payload['figures'][0]['figure']['data'][1]
        self.assertEqual(overlay_trace['y'], expected_rolling)
        self.assertIn('3-point avg', overlay_trace['name'])


class Phase72BYearlyAndGuardrailsTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='phase72b-owner@example.test',
            password='Phase72B-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='phase72b-other@example.test',
            password='Phase72B-Test-Password-456!',
        )
        self.tz = timezone.get_current_timezone()

    def create_record(
        self,
        record_type,
        recorded_dt,
        *,
        user=None,
        value=Decimal('72'),
        systolic=120,
        diastolic=80,
        unit=None,
        notes='Synthetic 7.2B note',
    ):
        units = {
            HealthRecord.RecordType.BLOOD_PRESSURE: HealthRecord.Unit.MMHG,
            HealthRecord.RecordType.HEART_RATE: HealthRecord.Unit.BPM,
            HealthRecord.RecordType.BLOOD_GLUCOSE: HealthRecord.Unit.MG_DL,
            HealthRecord.RecordType.BODY_TEMPERATURE: HealthRecord.Unit.CELSIUS,
        }
        fields = {
            'user': user or self.user,
            'record_type': record_type,
            'recorded_at': recorded_dt,
            'unit': unit or units[record_type],
            'notes': notes,
        }
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            fields.update(systolic=systolic, diastolic=diastolic, measurement_value=None)
        else:
            fields.update(systolic=None, diastolic=None, measurement_value=value)
        return HealthRecord.objects.create(**fields)

    def local_dt(self, day, hour=12, minute=0):
        return timezone.make_aware(datetime.combine(day, time(hour, minute)), self.tz)

    def get_series(self, insights, record_type, unit):
        return next(
            item
            for item in insights['series']
            if item['record_type'] == record_type and item['unit'] == unit
        )

    def test_yearly_aggregation_partial_year_leap_day_and_unit_component_separation(self):
        # Leap year 2024 (including Feb 29), Dec 31 -> Jan 1 transition into 2025, partial 2026
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.local_dt(date(2024, 2, 29)),
            value=Decimal('60'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.local_dt(date(2024, 12, 31)),
            value=Decimal('80'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.local_dt(date(2025, 1, 1)),
            value=Decimal('100'),
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.local_dt(date(2026, 3, 15)),
            value=Decimal('75'),
        )
        # Other user record must stay isolated
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.local_dt(date(2024, 6, 1)),
            user=self.other_user,
            value=Decimal('199'),
        )
        # BP systolic/diastolic separation
        self.create_record(
            HealthRecord.RecordType.BLOOD_PRESSURE,
            self.local_dt(date(2024, 2, 29)),
            systolic=120,
            diastolic=80,
        )
        self.create_record(
            HealthRecord.RecordType.BLOOD_PRESSURE,
            self.local_dt(date(2024, 10, 10)),
            systolic=140,
            diastolic=90,
        )
        # Temperature °C / °F separation
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            self.local_dt(date(2024, 5, 1)),
            value=Decimal('36.6'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            self.local_dt(date(2025, 5, 1)),
            value=Decimal('98.6'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )

        # Partial year range in 2024 captures leap-year Feb 29 only
        partial = get_user_health_insights(
            self.user,
            start_date=date(2024, 2, 1),
            end_date=date(2024, 3, 1),
            period='year',
        )
        partial_hr = self.get_series(partial, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertEqual([p['label'] for p in partial_hr['points']], ['2024'])
        self.assertEqual(partial_hr['points'][0]['measurement_count'], 1)
        self.assertEqual(partial_hr['points'][0]['statistics']['average'], 60.0)

        # Multi-year default (5 calendar years ending 2026-06-01 -> 2022..2026)
        shared_df = get_user_records_dataframe(self.user)
        with self.assertNumQueries(0):
            insights = get_user_health_insights(
                self.user,
                end_date=date(2026, 6, 1),
                period='year',
                dataframe=shared_df,
            )
        self.assertEqual(insights['period'], 'year')
        self.assertEqual(insights['start_date'], '2022-01-01')

        hr = self.get_series(insights, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertEqual([p['label'] for p in hr['points']], ['2022', '2023', '2024', '2025', '2026'])
        self.assertEqual([p['measurement_count'] for p in hr['points']], [0, 0, 2, 1, 1])
        self.assertEqual(hr['points'][2]['statistics']['average'], 70.0)
        self.assertEqual(hr['points'][3]['statistics']['average'], 100.0)
        self.assertEqual(hr['points'][4]['statistics']['average'], 75.0)
        self.assertEqual(hr['points'][0]['statistic_rows'], [])
        self.assertIsNone(hr['points'][0]['statistics']['average'])

        bp = self.get_series(insights, HealthRecord.RecordType.BLOOD_PRESSURE, HealthRecord.Unit.MMHG)
        self.assertEqual(bp['points'][2]['statistics']['average_systolic'], 130.0)
        self.assertEqual(bp['points'][2]['statistics']['average_diastolic'], 85.0)

        temp_c = self.get_series(insights, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS)
        temp_f = self.get_series(insights, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.FAHRENHEIT)
        self.assertEqual(temp_c['points'][2]['statistics']['average'], 36.6)
        self.assertEqual(temp_c['points'][3]['measurement_count'], 0)
        self.assertEqual(temp_f['points'][2]['measurement_count'], 0)
        self.assertEqual(temp_f['points'][3]['statistics']['average'], 98.6)

        # Phase 7.2A percentage_change compatibility preserved
        self.assertIn('percentage_change', insights['comparisons'][0]['statistic_rows'][0])

    def test_local_timezone_bucketing_near_utc_midnight(self):
        from datetime import timezone as dt_timezone
        from django.test import override_settings

        # 2024-12-31T20:00:00Z is 2025-01-01T01:30:00+05:30 in Asia/Kolkata
        utc_instant = datetime(2024, 12, 31, 20, 0, tzinfo=dt_timezone.utc)
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            utc_instant,
            value=Decimal('71'),
        )
        with override_settings(TIME_ZONE='Asia/Kolkata'):
            timezone.activate('Asia/Kolkata')
            try:
                insights = get_user_health_insights(
                    self.user,
                    start_date=date(2024, 1, 1),
                    end_date=date(2025, 12, 31),
                    period='year',
                )
            finally:
                timezone.deactivate()

        hr = self.get_series(insights, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertEqual([p['measurement_count'] for p in hr['points']], [0, 1])
        self.assertEqual(hr['points'][1]['label'], '2025')

    def test_bucket_guardrails_extreme_ranges_and_calendar_overflow(self):
        from .services import MAX_INSIGHT_BUCKETS
        from .services.insights import _estimate_bucket_count

        # O(1) count matches exact limit boundary (525 allowed, 526 rejected)
        start_525 = date(2016, 1, 4)
        end_525 = start_525 + timedelta(weeks=MAX_INSIGHT_BUCKETS - 1)
        self.assertEqual(_estimate_bucket_count(start_525, end_525, 'week'), MAX_INSIGHT_BUCKETS)
        ok_insights = get_user_health_insights(
            self.user,
            start_date=start_525,
            end_date=end_525,
            period='week',
        )
        self.assertEqual(
            len(self.get_series(ok_insights, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)['points']),
            MAX_INSIGHT_BUCKETS,
        )

        # 526 weekly buckets rejected before DB query
        with self.assertNumQueries(0):
            with self.assertRaises(ValidationError):
                get_user_health_insights(
                    self.user,
                    start_date=start_525,
                    end_date=end_525 + timedelta(days=7),
                    period='week',
                )

        # Extreme multi-century weekly range rejected immediately
        with self.assertNumQueries(0):
            with self.assertRaises(ValidationError):
                get_user_health_insights(
                    self.user,
                    start_date=date(1000, 1, 1),
                    end_date=date(3000, 12, 31),
                    period='week',
                )

        # Year 9999 valid ranges do NOT overflow
        for period, start_d, end_d, expected_label in (
            ('year', date(9999, 1, 1), date(9999, 12, 31), '9999'),
            ('month', date(9999, 12, 1), date(9999, 12, 31), 'December 9999'),
            ('week', date(9999, 12, 27), date(9999, 12, 31), 'Week of 9999-12-27'),
        ):
            with self.subTest(period=period):
                result = get_user_health_insights(
                    self.user,
                    start_date=start_d,
                    end_date=end_d,
                    period=period,
                )
                hr = self.get_series(result, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
                self.assertEqual([p['label'] for p in hr['points']], [expected_label])

        # Early-year default window (year <= 4) raises ValidationError cleanly
        with self.assertRaises(ValidationError):
            get_user_health_insights(self.user, end_date=date(4, 6, 1), period='year')

        # Empty dataset produces valid empty yearly points
        empty = get_user_health_insights(
            self.user,
            start_date=date(2022, 1, 1),
            end_date=date(2025, 12, 31),
            period='year',
        )
        empty_hr = self.get_series(empty, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertFalse(empty_hr['has_measurements'])
        self.assertEqual([p['measurement_count'] for p in empty_hr['points']], [0, 0, 0, 0])

    def test_vectorized_grouping_matches_expected_weekly_and_monthly_results_without_mutation(self):
        from .services.insights import _build_period_series, _localize_records

        for day_val, hr_val in (
            (date(2025, 1, 6), Decimal('60')),
            (date(2025, 1, 10), Decimal('80')),
            (date(2025, 1, 15), Decimal('100')),
            (date(2025, 2, 3), Decimal('70')),
        ):
            self.create_record(
                HealthRecord.RecordType.HEART_RATE,
                self.local_dt(day_val),
                value=hr_val,
            )

        localized = _localize_records(get_user_records_dataframe(self.user))
        original = localized.copy(deep=True)

        weekly = _build_period_series(localized, date(2025, 1, 6), date(2025, 2, 9), 'week')
        monthly = _build_period_series(localized, date(2025, 1, 1), date(2025, 2, 28), 'month')
        pd.testing.assert_frame_equal(localized, original)

        weekly_hr = next(s for s in weekly if s['record_type'] == HealthRecord.RecordType.HEART_RATE)
        self.assertEqual([p['measurement_count'] for p in weekly_hr['points']], [2, 1, 0, 0, 1])
        self.assertEqual(weekly_hr['points'][0]['statistics']['average'], 70.0)
        self.assertEqual(weekly_hr['points'][1]['statistics']['average'], 100.0)
        self.assertEqual(weekly_hr['points'][4]['statistics']['average'], 70.0)

        monthly_hr = next(s for s in monthly if s['record_type'] == HealthRecord.RecordType.HEART_RATE)
        self.assertEqual([p['measurement_count'] for p in monthly_hr['points']], [3, 1])
        self.assertEqual(monthly_hr['points'][0]['statistics']['average'], 80.0)
        self.assertEqual(monthly_hr['points'][0]['statistics']['minimum'], 60.0)
        self.assertEqual(monthly_hr['points'][0]['statistics']['maximum'], 100.0)
        self.assertEqual(monthly_hr['points'][1]['statistics']['average'], 70.0)


class Phase72CCustomPeriodComparisonTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='phase72c-owner@example.test',
            password='Phase72C-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='phase72c-other@example.test',
            password='Phase72C-Test-Password-456!',
        )
        self.tz = timezone.get_current_timezone()

    def local_dt(self, day, hour=12, minute=0):
        return timezone.make_aware(datetime.combine(day, time(hour, minute)), self.tz)

    def create_record(
        self,
        record_type,
        recorded_dt,
        *,
        user=None,
        value=Decimal('72'),
        systolic=120,
        diastolic=80,
        unit=None,
        notes='Private 7.2C synthetic note',
    ):
        units = {
            HealthRecord.RecordType.BLOOD_PRESSURE: HealthRecord.Unit.MMHG,
            HealthRecord.RecordType.HEART_RATE: HealthRecord.Unit.BPM,
            HealthRecord.RecordType.BLOOD_GLUCOSE: HealthRecord.Unit.MG_DL,
            HealthRecord.RecordType.BODY_TEMPERATURE: HealthRecord.Unit.CELSIUS,
        }
        fields = {
            'user': user or self.user,
            'record_type': record_type,
            'recorded_at': recorded_dt,
            'unit': unit or units[record_type],
            'notes': notes,
        }
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            fields.update(systolic=systolic, diastolic=diastolic, measurement_value=None)
        else:
            fields.update(systolic=None, diastolic=None, measurement_value=value)
        return HealthRecord.objects.create(**fields)

    def get_metric(self, comparison, record_type, unit):
        return next(
            m for m in comparison['metrics']
            if m['record_type'] == record_type and m['unit'] == unit
        )

    def test_non_adjacent_unequal_periods_exact_stats_and_changes(self):
        from .services import compare_date_ranges

        # Period A (baseline): 5 days, HR = [60, 70, 80] -> mean=70, median=70, min=60, max=80, std=10, var=100, range=20, iqr=10, p25=65, p75=75, p90=78
        a_start, a_end = date(2025, 1, 1), date(2025, 1, 5)
        for day_val, hr_val in ((date(2025, 1, 1), 60), (date(2025, 1, 3), 70), (date(2025, 1, 5), 80)):
            self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(day_val), value=Decimal(str(hr_val)))

        # Period B (target): 10 days (unequal), HR = [90, 100, 110] -> mean=100 (+30, +42.8571%), glucose decreasing
        b_start, b_end = date(2025, 2, 1), date(2025, 2, 10)
        for day_val, hr_val in ((date(2025, 2, 1), 90), (date(2025, 2, 5), 100), (date(2025, 2, 10), 110)):
            self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(day_val), value=Decimal(str(hr_val)))

        # Negative change in Blood Glucose: Period A=120 -> Period B=90 (-30, -25.0%)
        self.create_record(HealthRecord.RecordType.BLOOD_GLUCOSE, self.local_dt(date(2025, 1, 2)), value=Decimal('120'))
        self.create_record(HealthRecord.RecordType.BLOOD_GLUCOSE, self.local_dt(date(2025, 2, 2)), value=Decimal('90'))

        # BP systolic/diastolic separation & °C/°F separation
        self.create_record(HealthRecord.RecordType.BLOOD_PRESSURE, self.local_dt(date(2025, 1, 2)), systolic=120, diastolic=80)
        self.create_record(HealthRecord.RecordType.BLOOD_PRESSURE, self.local_dt(date(2025, 2, 2)), systolic=132, diastolic=76)
        self.create_record(HealthRecord.RecordType.BODY_TEMPERATURE, self.local_dt(date(2025, 1, 2)), value=Decimal('36.5'), unit=HealthRecord.Unit.CELSIUS)
        self.create_record(HealthRecord.RecordType.BODY_TEMPERATURE, self.local_dt(date(2025, 2, 2)), value=Decimal('98.6'), unit=HealthRecord.Unit.FAHRENHEIT)

        result = compare_date_ranges(self.user, a_start, a_end, b_start, b_end)

        self.assertEqual(result['baseline'], 'period_a')
        self.assertEqual(result['target'], 'period_b')
        self.assertEqual(result['period_a']['duration_days'], 5)
        self.assertEqual(result['period_b']['duration_days'], 10)
        self.assertFalse(result['overlap_detected'])
        self.assertEqual(result['overlap_days'], 0)
        self.assertIn('not medical advice', result['disclaimer'].casefold())

        hr = self.get_metric(result, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        hr_comp = hr['components']['value']
        self.assertEqual(hr['period_a_count'], 3)
        self.assertEqual(hr['period_b_count'], 3)
        self.assertEqual(hr['measurement_count_change'], 0)
        self.assertEqual(hr_comp['period_a']['mean'], 70.0)
        self.assertEqual(hr_comp['period_a']['median'], 70.0)
        self.assertEqual(hr_comp['period_a']['min'], 60.0)
        self.assertEqual(hr_comp['period_a']['max'], 80.0)
        self.assertEqual(hr_comp['period_a']['std'], 10.0)
        self.assertEqual(hr_comp['period_a']['variance'], 100.0)
        self.assertEqual(hr_comp['period_a']['range'], 20.0)
        self.assertEqual(hr_comp['period_a']['iqr'], 10.0)
        self.assertEqual(hr_comp['period_a']['p25'], 65.0)
        self.assertEqual(hr_comp['period_a']['p75'], 75.0)
        self.assertEqual(hr_comp['period_a']['p90'], 78.0)
        self.assertEqual(hr_comp['absolute_change']['mean'], 30.0)
        self.assertAlmostEqual(hr_comp['percentage_change']['mean'], 42.8571, places=4)

        glucose = self.get_metric(result, HealthRecord.RecordType.BLOOD_GLUCOSE, HealthRecord.Unit.MG_DL)
        g_comp = glucose['components']['value']
        self.assertEqual(g_comp['absolute_change']['mean'], -30.0)
        self.assertEqual(g_comp['percentage_change']['mean'], -25.0)

        bp = self.get_metric(result, HealthRecord.RecordType.BLOOD_PRESSURE, HealthRecord.Unit.MMHG)
        self.assertEqual(bp['components']['systolic']['absolute_change']['mean'], 12.0)
        self.assertEqual(bp['components']['systolic']['percentage_change']['mean'], 10.0)
        self.assertEqual(bp['components']['diastolic']['absolute_change']['mean'], -4.0)
        self.assertEqual(bp['components']['diastolic']['percentage_change']['mean'], -5.0)

        temp_c = self.get_metric(result, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS)
        temp_f = self.get_metric(result, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.FAHRENHEIT)
        self.assertEqual(temp_c['period_a_count'], 1)
        self.assertEqual(temp_c['period_b_count'], 0)
        self.assertEqual(temp_f['period_a_count'], 0)
        self.assertEqual(temp_f['period_b_count'], 1)

    def test_adjacent_and_overlapping_periods(self):
        from .services import compare_date_ranges

        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(date(2025, 3, 1)), value=Decimal('60'))
        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(date(2025, 3, 3)), value=Decimal('80'))
        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(date(2025, 3, 5)), value=Decimal('100'))

        # Adjacent: Mar 1-2 vs Mar 3-5 -> no overlap
        adjacent = compare_date_ranges(
            self.user,
            date(2025, 3, 1),
            date(2025, 3, 2),
            date(2025, 3, 3),
            date(2025, 3, 5),
        )
        self.assertFalse(adjacent['overlap_detected'])
        self.assertEqual(adjacent['overlap_days'], 0)
        adj_hr = self.get_metric(adjacent, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertEqual(adj_hr['components']['value']['period_a']['mean'], 60.0)
        self.assertEqual(adj_hr['components']['value']['period_b']['mean'], 90.0)

        # Partial overlap: Mar 1-3 vs Mar 3-5 -> overlap_days == 1
        overlapping = compare_date_ranges(
            self.user,
            date(2025, 3, 1),
            date(2025, 3, 3),
            date(2025, 3, 3),
            date(2025, 3, 5),
        )
        self.assertTrue(overlapping['overlap_detected'])
        self.assertEqual(overlapping['overlap_days'], 1)

    def test_validation_rejects_identical_reversed_and_non_calendar_ranges(self):
        from .services import compare_date_ranges

        with self.assertRaises(ValidationError):
            compare_date_ranges(
                self.user,
                date(2025, 1, 1),
                date(2025, 1, 5),
                date(2025, 1, 1),
                date(2025, 1, 5),
            )
        with self.assertRaises(ValidationError):
            compare_date_ranges(
                self.user,
                date(2025, 1, 5),
                date(2025, 1, 1),
                date(2025, 2, 1),
                date(2025, 2, 5),
            )
        with self.assertRaises(ValidationError):
            compare_date_ranges(
                self.user,
                date(2025, 1, 1),
                date(2025, 1, 5),
                date(2025, 2, 5),
                date(2025, 2, 1),
            )
        with self.assertRaises(ValidationError):
            compare_date_ranges(
                self.user,
                self.local_dt(date(2025, 1, 1)),
                date(2025, 1, 5),
                date(2025, 2, 1),
                date(2025, 2, 5),
            )

    def test_zero_baseline_and_empty_periods(self):
        from .services import compare_date_ranges

        # Both periods completely empty
        both_empty = compare_date_ranges(
            self.user,
            date(2025, 4, 1),
            date(2025, 4, 5),
            date(2025, 5, 1),
            date(2025, 5, 5),
        )
        empty_hr = self.get_metric(both_empty, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertEqual(empty_hr['period_a_count'], 0)
        self.assertEqual(empty_hr['period_b_count'], 0)
        self.assertIsNone(empty_hr['components']['value']['absolute_change']['mean'])
        self.assertIsNone(empty_hr['components']['value']['percentage_change']['mean'])

        # Zero baseline in Period A (0.00 °C -> 2.00 °C): absolute_change=2.0, percentage_change=None
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            self.local_dt(date(2025, 4, 2)),
            value=Decimal('0.00'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        self.create_record(
            HealthRecord.RecordType.BODY_TEMPERATURE,
            self.local_dt(date(2025, 5, 2)),
            value=Decimal('2.00'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        # Empty Period A only for Heart Rate
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            self.local_dt(date(2025, 5, 2)),
            value=Decimal('75'),
        )

        res = compare_date_ranges(
            self.user,
            date(2025, 4, 1),
            date(2025, 4, 5),
            date(2025, 5, 1),
            date(2025, 5, 5),
        )
        temp_c = self.get_metric(res, HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS)
        self.assertEqual(temp_c['components']['value']['absolute_change']['mean'], 2.0)
        self.assertIsNone(temp_c['components']['value']['percentage_change']['mean'])

        hr_only_b = self.get_metric(res, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertEqual(hr_only_b['period_a_count'], 0)
        self.assertEqual(hr_only_b['period_b_count'], 1)
        self.assertEqual(hr_only_b['measurement_count_change'], 1)
        self.assertIsNone(hr_only_b['components']['value']['absolute_change']['mean'])
        self.assertIsNone(hr_only_b['components']['value']['percentage_change']['mean'])

    def test_timezone_local_boundaries_isolation_privacy_immutability_and_zero_queries(self):
        from datetime import timezone as dt_timezone
        from django.test import override_settings
        from .services import compare_date_ranges

        # 2025-05-31T20:00:00Z == 2025-06-01T01:30:00+05:30 in Asia/Kolkata
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            datetime(2025, 5, 31, 20, 0, tzinfo=dt_timezone.utc),
            value=Decimal('84'),
            notes='Owner private note',
        )
        self.create_record(
            HealthRecord.RecordType.HEART_RATE,
            datetime(2025, 6, 1, 10, 0, tzinfo=dt_timezone.utc),
            user=self.other_user,
            value=Decimal('195'),
            notes='Other user private note',
        )

        with override_settings(TIME_ZONE='Asia/Kolkata'):
            timezone.activate('Asia/Kolkata')
            try:
                tz_res = compare_date_ranges(
                    self.user,
                    date(2025, 5, 1),
                    date(2025, 5, 31),
                    date(2025, 6, 1),
                    date(2025, 6, 30),
                )
            finally:
                timezone.deactivate()

        tz_hr = self.get_metric(tz_res, HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)
        self.assertEqual(tz_hr['period_a_count'], 0)
        self.assertEqual(tz_hr['period_b_count'], 1)
        self.assertEqual(tz_hr['components']['value']['period_b']['mean'], 84.0)

        with self.assertRaises(PermissionDenied):
            compare_date_ranges(
                AnonymousUser(),
                date(2025, 5, 1),
                date(2025, 5, 31),
                date(2025, 6, 1),
                date(2025, 6, 30),
            )

        # Supplied DataFrame with extra private columns: 0 SQL queries, no mutation, no leakage
        shared_df = get_user_records_dataframe(self.user)
        noisy_df = shared_df.copy(deep=True)
        noisy_df['notes'] = 'Must not leak'
        noisy_df['user_id'] = 12345
        snapshot = noisy_df.copy(deep=True)

        with self.assertNumQueries(0):
            df_res = compare_date_ranges(
                self.user,
                date(2025, 5, 1),
                date(2025, 5, 31),
                date(2025, 6, 1),
                date(2025, 6, 30),
                dataframe=noisy_df,
            )

        pd.testing.assert_frame_equal(noisy_df, snapshot)
        serialized = json.dumps(df_res, allow_nan=False)
        self.assertNotIn('Owner private note', serialized)
        self.assertNotIn('Other user private note', serialized)
        self.assertNotIn('Must not leak', serialized)
        self.assertNotIn('user_id', serialized)
        self.assertNotIn('record_id', serialized)
        self.assertNotIn(self.user.email, serialized)
        self.assertNotIn(self.other_user.email, serialized)

    def test_build_period_comparison_chart_grouped_bars_and_json_safety(self):
        from .services import build_period_comparison_chart

        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(date(2025, 1, 2)), value=Decimal('64'))
        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(date(2025, 2, 2)), value=Decimal('76'))
        self.create_record(HealthRecord.RecordType.BLOOD_PRESSURE, self.local_dt(date(2025, 1, 2)), systolic=120, diastolic=80)
        self.create_record(HealthRecord.RecordType.BODY_TEMPERATURE, self.local_dt(date(2025, 1, 2)), value=Decimal('36.6'), unit=HealthRecord.Unit.CELSIUS)
        self.create_record(HealthRecord.RecordType.BODY_TEMPERATURE, self.local_dt(date(2025, 2, 2)), value=Decimal('98.6'), unit=HealthRecord.Unit.FAHRENHEIT)

        shared_df = get_user_records_dataframe(self.user)
        with self.assertNumQueries(0):
            payload = build_period_comparison_chart(
                self.user,
                date(2025, 1, 1),
                date(2025, 1, 5),
                date(2025, 2, 1),
                date(2025, 2, 5),
                dataframe=shared_df,
            )

        serialized = json.dumps(payload, allow_nan=False)
        self.assertNotIn('NaN', serialized)
        self.assertNotIn('Infinity', serialized)

        # 4 separate figures: BP (mmHg), HR (BPM), Temp (°C), Temp (°F) — Glucose skipped since empty in both
        self.assertEqual(len(payload['figures']), 4)
        by_key = {(f['record_type'], f['unit']): f for f in payload['figures']}
        self.assertIn((HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.CELSIUS), by_key)
        self.assertIn((HealthRecord.RecordType.BODY_TEMPERATURE, HealthRecord.Unit.FAHRENHEIT), by_key)

        hr_fig = by_key[(HealthRecord.RecordType.HEART_RATE, HealthRecord.Unit.BPM)]['figure']
        self.assertEqual(hr_fig['layout']['barmode'], 'group')
        self.assertEqual(hr_fig['layout']['xaxis']['type'], 'category')
        self.assertEqual(len(hr_fig['data']), 2)
        self.assertIn('Period A', hr_fig['data'][0]['name'])
        self.assertIn('Period B', hr_fig['data'][1]['name'])
        self.assertEqual(hr_fig['data'][0]['y'], [64.0, 64.0, 64.0, 64.0])
        self.assertEqual(hr_fig['data'][1]['y'], [76.0, 76.0, 76.0, 76.0])

        # BP keeps systolic & diastolic separate, and handles missing Period B cleanly with None
        bp_fig = by_key[(HealthRecord.RecordType.BLOOD_PRESSURE, HealthRecord.Unit.MMHG)]['figure']
        self.assertEqual(len(bp_fig['data'][0]['x']), 8)
        self.assertEqual(bp_fig['data'][0]['y'][:4], [120.0, 120.0, 120.0, 120.0])
        self.assertEqual(bp_fig['data'][0]['y'][4:], [80.0, 80.0, 80.0, 80.0])
        self.assertEqual(bp_fig['data'][1]['y'], [None] * 8)


class Phase72DMultiMetricComparisonTests(TestCase):
    def setUp(self):
        user_model = get_user_model()
        self.user = user_model.objects.create_user(
            email='phase72d-owner@example.test',
            password='Phase72D-Test-Password-123!',
        )
        self.other_user = user_model.objects.create_user(
            email='phase72d-other@example.test',
            password='Phase72D-Test-Password-456!',
        )
        self.tz = timezone.get_current_timezone()

    def local_dt(self, day, hour=10, minute=0):
        return timezone.make_aware(datetime.combine(day, time(hour, minute)), self.tz)

    def create_record(
        self,
        record_type,
        recorded_dt,
        *,
        user=None,
        value=Decimal('72'),
        systolic=120,
        diastolic=80,
        unit=None,
        notes='Private 7.2D synthetic note',
    ):
        units = {
            HealthRecord.RecordType.BLOOD_PRESSURE: HealthRecord.Unit.MMHG,
            HealthRecord.RecordType.HEART_RATE: HealthRecord.Unit.BPM,
            HealthRecord.RecordType.BLOOD_GLUCOSE: HealthRecord.Unit.MG_DL,
            HealthRecord.RecordType.BODY_TEMPERATURE: HealthRecord.Unit.CELSIUS,
        }
        fields = {
            'user': user or self.user,
            'record_type': record_type,
            'recorded_at': recorded_dt,
            'unit': unit or units[record_type],
            'notes': notes,
        }
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            fields.update(systolic=systolic, diastolic=diastolic, measurement_value=None)
        else:
            fields.update(systolic=None, diastolic=None, measurement_value=value)
        return HealthRecord.objects.create(**fields)

    def test_all_six_supported_series_keys_and_separation(self):
        from .services import METRIC_SERIES_SPECS, compare_multiple_metrics

        d1 = date(2025, 1, 1)
        d2 = date(2025, 1, 2)
        for day_val, sys_v, dia_v in ((d1, 120, 80), (d2, 130, 86)):
            self.create_record(HealthRecord.RecordType.BLOOD_PRESSURE, self.local_dt(day_val), systolic=sys_v, diastolic=dia_v)
        for day_val, val in ((d1, 60), (d2, 80)):
            self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(day_val), value=Decimal(str(val)))
        for day_val, val in ((d1, 90), (d2, 110)):
            self.create_record(HealthRecord.RecordType.BLOOD_GLUCOSE, self.local_dt(day_val), value=Decimal(str(val)))
        for day_val, val in ((d1, '36.5'), (d2, '37.5')):
            self.create_record(HealthRecord.RecordType.BODY_TEMPERATURE, self.local_dt(day_val), value=Decimal(val), unit=HealthRecord.Unit.CELSIUS)
        for day_val, val in ((d1, '98.0'), (d2, '100.0')):
            self.create_record(HealthRecord.RecordType.BODY_TEMPERATURE, self.local_dt(day_val), value=Decimal(val), unit=HealthRecord.Unit.FAHRENHEIT)

        all_keys = list(METRIC_SERIES_SPECS.keys())
        self.assertEqual(len(all_keys), 6)

        result = compare_multiple_metrics(
            self.user,
            all_keys,
            mode='normalized',
        )
        self.assertEqual(result['axis_strategy'], 'normalized')
        self.assertEqual(result['distinct_units'], ['mmHg', 'BPM', 'mg/dL', '°C', '°F'])
        self.assertEqual(result['daily_co_occurrence_count'], 2)
        self.assertEqual(result['daily_co_occurrence_dates'], ['2025-01-01', '2025-01-02'])

        by_key = {s['key']: s for s in result['series']}
        self.assertEqual(by_key['blood_pressure:systolic']['points'][0]['raw_value'], 120.0)
        self.assertEqual(by_key['blood_pressure:diastolic']['points'][0]['raw_value'], 80.0)
        self.assertEqual(by_key['body_temperature:value:c']['unit'], '°C')
        self.assertEqual(by_key['body_temperature:value:c']['points'][0]['raw_value'], 36.5)
        self.assertEqual(by_key['body_temperature:value:f']['unit'], '°F')
        self.assertEqual(by_key['body_temperature:value:f']['points'][0]['raw_value'], 98.0)

    def test_invalid_series_keys_and_modes_rejected(self):
        from .services import compare_multiple_metrics

        with self.assertRaises(ValidationError):
            compare_multiple_metrics(self.user, [])
        with self.assertRaises(ValidationError):
            compare_multiple_metrics(self.user, 'heart_rate:value')
        with self.assertRaises(ValidationError):
            compare_multiple_metrics(self.user, ['unknown:metric'])
        with self.assertRaises(ValidationError):
            compare_multiple_metrics(self.user, ['heart_rate:value'], mode='invalid_mode')

    def test_same_unit_single_axis_and_two_unit_dual_axis_and_three_unit_rejected(self):
        from .services import build_multi_metric_comparison_chart, compare_multiple_metrics

        d1 = date(2025, 2, 1)
        d2 = date(2025, 2, 2)
        self.create_record(HealthRecord.RecordType.BLOOD_PRESSURE, self.local_dt(d1), systolic=120, diastolic=80)
        self.create_record(HealthRecord.RecordType.BLOOD_PRESSURE, self.local_dt(d2), systolic=126, diastolic=82)
        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(d1), value=Decimal('70'))
        self.create_record(HealthRecord.RecordType.BLOOD_GLUCOSE, self.local_dt(d1), value=Decimal('100'))

        # Same unit (BP systolic + diastolic -> single_axis, no yaxis2)
        same_unit_chart = build_multi_metric_comparison_chart(
            self.user,
            ['blood_pressure:systolic', 'blood_pressure:diastolic'],
            mode='dual_axis',
        )
        self.assertEqual(same_unit_chart['axis_strategy'], 'single_axis')
        self.assertNotIn('yaxis2', same_unit_chart['figure']['layout'])
        self.assertEqual(same_unit_chart['figure']['layout']['yaxis']['title']['text'], 'Value (mmHg)')

        # Two distinct units -> dual_axis with yaxis2
        dual_chart = build_multi_metric_comparison_chart(
            self.user,
            ['heart_rate:value', 'blood_glucose:value'],
            mode='dual_axis',
        )
        self.assertEqual(dual_chart['axis_strategy'], 'dual_axis')
        self.assertIn('yaxis2', dual_chart['figure']['layout'])
        self.assertEqual(dual_chart['figure']['layout']['yaxis']['title']['text'], 'Value (BPM)')
        self.assertEqual(dual_chart['figure']['layout']['yaxis2']['title']['text'], 'Value (mg/dL)')
        self.assertEqual(dual_chart['figure']['data'][1]['yaxis'], 'y2')
        self.assertEqual(dual_chart['figure']['data'][0]['customdata'], [[70.0, 'BPM']])
        self.assertEqual(dual_chart['figure']['data'][1]['customdata'], [[100.0, 'mg/dL']])

        # Three distinct units in dual_axis mode -> ValidationError
        with self.assertRaises(ValidationError):
            compare_multiple_metrics(
                self.user,
                ['heart_rate:value', 'blood_glucose:value', 'blood_pressure:systolic'],
                mode='dual_axis',
            )

    def test_z_score_calculation_zero_variance_insufficient_data_and_missing(self):
        from .services import build_multi_metric_comparison_chart, compare_multiple_metrics

        # Heart rate: [60, 70, 80] -> mean=70, std=10 (ddof=1) -> z=[-1.0, 0.0, 1.0]
        for day_val, val in ((date(2025, 3, 1), 60), (date(2025, 3, 2), 70), (date(2025, 3, 3), 80)):
            self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(day_val), value=Decimal(str(val)))

        # Glucose: constant [100, 100] -> zero_variance
        for day_val in (date(2025, 3, 1), date(2025, 3, 2)):
            self.create_record(HealthRecord.RecordType.BLOOD_GLUCOSE, self.local_dt(day_val), value=Decimal('100'))

        # Temperature °C: 1 point -> insufficient_data
        self.create_record(HealthRecord.RecordType.BODY_TEMPERATURE, self.local_dt(date(2025, 3, 1)), value=Decimal('36.6'), unit=HealthRecord.Unit.CELSIUS)

        # Temperature °F: 0 points -> insufficient_data
        chart_payload = build_multi_metric_comparison_chart(
            self.user,
            ['heart_rate:value', 'blood_glucose:value', 'body_temperature:value:c', 'body_temperature:value:f'],
            mode='normalized',
        )
        serialized = json.dumps(chart_payload, allow_nan=False)
        self.assertNotIn('NaN', serialized)
        self.assertNotIn('Infinity', serialized)

        self.assertIn('z-score', chart_payload['figure']['layout']['yaxis']['title']['text'].casefold())
        self.assertEqual(len(chart_payload['figure']['data']), 1)
        hr_trace = chart_payload['figure']['data'][0]
        self.assertEqual(hr_trace['y'], [-1.0, 0.0, 1.0])
        self.assertEqual(
            hr_trace['customdata'],
            [[60.0, 'BPM'], [70.0, 'BPM'], [80.0, 'BPM']],
        )

        skipped_by_key = {item['key']: item['reason'] for item in chart_payload['skipped_series']}
        self.assertEqual(
            skipped_by_key,
            {
                'blood_glucose:value': 'zero_variance',
                'body_temperature:value:c': 'insufficient_data',
                'body_temperature:value:f': 'insufficient_data',
            },
        )
        self.assertEqual(chart_payload['daily_co_occurrence_count'], 0)

        # Non-finite values in supplied dataframe are safely ignored
        df = get_user_records_dataframe(self.user)
        nan_row = pd.DataFrame(
            [{
                'record_id': 999,
                'record_type': HealthRecord.RecordType.HEART_RATE,
                'recorded_at': pd.Timestamp(self.local_dt(date(2025, 3, 4))),
                'systolic': None,
                'diastolic': None,
                'measurement_value': np.nan,
                'unit': HealthRecord.Unit.BPM,
            }],
            columns=DATAFRAME_COLUMNS,
        )
        with_nan = pd.concat([df, nan_row], ignore_index=True)
        res = compare_multiple_metrics(self.user, ['heart_rate:value'], mode='normalized', dataframe=with_nan)
        self.assertEqual(res['series'][0]['measurement_count'], 3)

    def test_anonymous_isolation_zero_queries_immutability_and_privacy(self):
        from .services import build_multi_metric_comparison_chart, compare_multiple_metrics

        d1 = date(2025, 4, 1)
        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(d1), value=Decimal('68'), notes='Owner private note')
        self.create_record(HealthRecord.RecordType.HEART_RATE, self.local_dt(d1), user=self.other_user, value=Decimal('199'), notes='Other private note')

        with self.assertRaises(PermissionDenied):
            compare_multiple_metrics(AnonymousUser(), ['heart_rate:value'])
        with self.assertRaises(PermissionDenied):
            build_multi_metric_comparison_chart(AnonymousUser(), ['heart_rate:value'])

        shared_df = get_user_records_dataframe(self.user)
        noisy_df = shared_df.copy(deep=True)
        noisy_df['notes'] = 'Must not leak'
        noisy_df['user_id'] = 99999
        snapshot = noisy_df.copy(deep=True)

        with self.assertNumQueries(0):
            res = compare_multiple_metrics(
                self.user,
                ['heart_rate:value'],
                mode='dual_axis',
                dataframe=noisy_df,
            )
            chart = build_multi_metric_comparison_chart(
                self.user,
                ['heart_rate:value'],
                mode='dual_axis',
                dataframe=noisy_df,
            )

        pd.testing.assert_frame_equal(noisy_df, snapshot)
        self.assertEqual(res['series'][0]['measurement_count'], 1)
        self.assertEqual(res['series'][0]['points'][0]['raw_value'], 68.0)

        for payload in (res, chart):
            serialized = json.dumps(payload, allow_nan=False)
            self.assertNotIn('Owner private note', serialized)
            self.assertNotIn('Other private note', serialized)
            self.assertNotIn('Must not leak', serialized)
            self.assertNotIn('user_id', serialized)
            self.assertNotIn('record_id', serialized)
            self.assertNotIn(self.user.email, serialized)
            self.assertNotIn(self.other_user.email, serialized)