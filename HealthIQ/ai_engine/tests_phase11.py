from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from allauth.account.models import EmailAddress
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.core.exceptions import PermissionDenied, ValidationError
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from accounts.services.data_lifecycle import delete_user_account
from analytics_engine.services.correlations import analyze_metric_correlations
from analytics_engine.services.period_summary import build_personalized_period_comparisons
from health_records.models import HealthRecord
from ml_engine.services import ALGORITHM_LINEAR_REGRESSION, train_anomaly_model, train_regression_model

from .models import HealthInsightRecord
from .services import build_personalized_insights, sync_user_insights


class Phase11TestMixin:
    def create_verified_user(self, email: str, full_name: str = 'Phase 11 User'):
        user = get_user_model().objects.create_user(
            email=email,
            password='P11-Strong-Password-123!',
            full_name=full_name,
        )
        EmailAddress.objects.create(
            user=user,
            email=email,
            primary=True,
            verified=True,
        )
        return user

    def create_record(
        self,
        user,
        *,
        record_type: str,
        unit: str,
        days_ago: int,
        value: float | None = None,
        systolic: int | None = None,
        diastolic: int | None = None,
        hour: int = 9,
        notes: str = 'Synthetic P11 note',
    ):
        ts = (timezone.now() - timedelta(days=days_ago)).replace(
            hour=hour,
            minute=0,
            second=0,
            microsecond=0,
        )
        if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
            return HealthRecord.objects.create(
                user=user,
                record_type=record_type,
                recorded_at=ts,
                systolic=int(systolic),
                diastolic=int(diastolic),
                unit=unit,
                notes=notes,
            )
        return HealthRecord.objects.create(
            user=user,
            record_type=record_type,
            recorded_at=ts,
            measurement_value=Decimal(str(round(value, 2))),
            unit=unit,
            notes=notes,
        )


class Phase11CorrelationAndPeriodTests(Phase11TestMixin, TestCase):
    def setUp(self):
        self.owner = self.create_verified_user('p11-corr-owner@example.test')
        self.other = self.create_verified_user('p11-corr-other@example.test')

    def test_correlation_requires_auth_and_enforces_minimum_samples(self):
        with self.assertRaises(PermissionDenied):
            analyze_metric_correlations(AnonymousUser())

        # Only 4 overlapping days (< minimum 6).
        for day in range(4):
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=day + 1,
                value=70 + day,
            )
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                unit=HealthRecord.Unit.MG_DL,
                days_ago=day + 1,
                value=95 + day * 2,
            )
        report = analyze_metric_correlations(
            self.owner,
            series_keys=['heart_rate:value', 'blood_glucose:value'],
        )
        self.assertEqual(report['available_pair_count'], 0)
        pair = report['all_pairs'][0]
        self.assertEqual(pair['status'], 'insufficient_data')
        self.assertFalse(pair['available'])
        self.assertEqual(pair['sample_size'], 4)

    def test_correlation_pearson_spearman_duplicate_aggregation_and_no_causation(self):
        # 10 shared days with strong positive relationship + duplicate same-day heart rate records.
        for day in range(10):
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=day + 1,
                value=65 + day * 2,
                hour=8,
            )
            # Duplicate same-day reading must be averaged so sample_size stays 10 (not 20).
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=day + 1,
                value=67 + day * 2,
                hour=18,
            )
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                unit=HealthRecord.Unit.MG_DL,
                days_ago=day + 1,
                value=90 + day * 4,
            )
        # Other user's inverted series must never contaminate owner's correlation.
        for day in range(10):
            self.create_record(
                self.other,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=day + 1,
                value=120 - day * 5,
            )
            self.create_record(
                self.other,
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                unit=HealthRecord.Unit.MG_DL,
                days_ago=day + 1,
                value=80 + day * 6,
            )

        report = analyze_metric_correlations(
            self.owner,
            series_keys=['heart_rate:value', 'blood_glucose:value'],
        )
        self.assertEqual(report['available_pair_count'], 1)
        pair = report['available_correlations'][0]
        self.assertEqual(pair['sample_size'], 10)
        self.assertEqual(pair['duplicate_days_aggregated'], 10)
        self.assertGreater(pair['pearson_r'], 0.95)
        self.assertGreater(pair['spearman_rho'], 0.95)
        self.assertTrue(pair['small_dataset_warning'])
        self.assertIn('does not imply causation', pair['summary'].lower())
        self.assertNotIn('causes ', pair['summary'].lower())

    def test_correlation_outlier_awareness_and_zero_variance(self):
        # Zero variance series rejected cleanly.
        for day in range(8):
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=day + 1,
                value=72.0,
            )
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                unit=HealthRecord.Unit.MG_DL,
                days_ago=day + 1,
                value=95 + day,
            )
        zero_var = analyze_metric_correlations(
            self.owner,
            series_keys=['heart_rate:value', 'blood_glucose:value'],
        )
        self.assertEqual(zero_var['all_pairs'][0]['status'], 'zero_variance')

        # Extreme outlier triggers outlier_warning and selects Spearman.
        outlier_user = self.create_verified_user('p11-corr-outlier@example.test')
        for day in range(16):
            hr = 200.0 if day == 8 else 65.0 + day
            gl = 90.0 + day * 2.0
            self.create_record(
                outlier_user,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=day + 1,
                value=hr,
            )
            self.create_record(
                outlier_user,
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                unit=HealthRecord.Unit.MG_DL,
                days_ago=day + 1,
                value=gl,
            )
        out_rep = analyze_metric_correlations(
            outlier_user,
            series_keys=['heart_rate:value', 'blood_glucose:value'],
        )
        pair = out_rep['available_correlations'][0]
        self.assertTrue(pair['outlier_warning'])
        self.assertEqual(pair['recommended_method'], 'spearman')

    def test_correlation_excludes_celsius_vs_fahrenheit_pair_and_validates_inputs(self):
        report = analyze_metric_correlations(
            self.owner,
            series_keys=['body_temperature:value:c', 'body_temperature:value:f'],
        )
        self.assertEqual(report['total_pairs_evaluated'], 0)
        with self.assertRaises(ValidationError):
            analyze_metric_correlations(self.owner, min_samples=1)
        with self.assertRaises(ValidationError):
            analyze_metric_correlations(self.owner, series_keys=['invalid:metric'])

    def test_period_comparisons_handle_missing_periods_and_zero_baseline(self):
        today = timezone.localdate()
        # Current 7-day window has heart rate; previous 7-day window is empty.
        for d in range(3):
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=d + 1,
                value=74 + d,
            )
        summary = build_personalized_period_comparisons(
            self.owner,
            start_date=today - timedelta(days=14),
            end_date=today,
        )
        hr_weekly = next(
            m for m in summary['weekly']['metrics'] if m['record_type'] == HealthRecord.RecordType.HEART_RATE
        )
        self.assertEqual(hr_weekly['status'], 'missing_previous')
        self.assertTrue(len(hr_weekly['warnings']) >= 1)

        # Synthetic zero-baseline DataFrame for Body Temperature (°C) -> percentage_change must be None.
        import pandas as pd

        prev_ts = timezone.now() - timedelta(days=10)
        curr_ts = timezone.now() - timedelta(days=2)
        zero_df = pd.DataFrame(
            [
                {
                    'record_id': 1,
                    'record_type': 'body_temperature',
                    'recorded_at': prev_ts,
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 0.0,
                    'unit': '°C',
                },
                {
                    'record_id': 2,
                    'record_type': 'body_temperature',
                    'recorded_at': curr_ts,
                    'systolic': None,
                    'diastolic': None,
                    'measurement_value': 36.8,
                    'unit': '°C',
                },
            ]
        )
        zero_summary = build_personalized_period_comparisons(
            self.owner,
            end_date=today,
            dataframe=zero_df,
        )
        temp_weekly = next(
            m for m in zero_summary['weekly']['metrics']
            if m['record_type'] == HealthRecord.RecordType.BODY_TEMPERATURE and m['unit'] == '°C'
        )
        self.assertEqual(temp_weekly['status'], 'comparable')
        self.assertTrue(temp_weekly['zero_baseline'])
        self.assertIsNone(temp_weekly['percentage_change'])
        self.assertIn('zero baseline', temp_weekly['narrative'].lower())


class Phase11InsightsEngineViewsAndLifecycleTests(Phase11TestMixin, TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.settings_override = override_settings(ML_MODELS_ROOT=Path(self.temp_dir.name))
        self.settings_override.enable()
        self.owner = self.create_verified_user('p11-owner@example.test', full_name='Insight Owner')
        self.other = self.create_verified_user('p11-other@example.test', full_name='Insight Other')

    def tearDown(self):
        self.settings_override.disable()
        self.temp_dir.cleanup()

    def _seed_rich_owner_data(self):
        # 15 heart rate readings with an increasing trend + 1 statistical outlier.
        for idx in range(15):
            val = 148.0 if idx == 7 else 68.0 + idx * 1.4
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.HEART_RATE,
                unit=HealthRecord.Unit.BPM,
                days_ago=18 - idx,
                value=val,
                notes='Private owner insight note XYZ',
            )
        # 12 blood glucose readings moving together with HR on shared days.
        for idx in range(12):
            self.create_record(
                self.owner,
                record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
                unit=HealthRecord.Unit.MG_DL,
                days_ago=15 - idx,
                value=92.0 + idx * 2.5,
            )
        # 2 sparse blood pressure readings far apart (>7 days) -> irregular cadence + insufficient trend.
        self.create_record(
            self.owner,
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            unit=HealthRecord.Unit.MMHG,
            days_ago=25,
            systolic=118,
            diastolic=76,
        )
        self.create_record(
            self.owner,
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            unit=HealthRecord.Unit.MMHG,
            days_ago=5,
            systolic=120,
            diastolic=78,
        )
        # Train local ML models so prediction + anomaly insights integrate cleanly.
        train_regression_model(self.owner, 'heart_rate:value', algorithm=ALGORITHM_LINEAR_REGRESSION)
        train_anomaly_model(self.owner, 'heart_rate:value')

    def test_insight_generation_prioritization_explainability_and_non_diagnostic_language(self):
        self._seed_rich_owner_data()
        bundle = build_personalized_insights(self.owner)
        insights = bundle['insights']
        self.assertGreaterEqual(len(insights), 4)

        categories = {item['category'] for item in insights}
        self.assertIn('anomaly', categories)
        self.assertIn('trend', categories)
        self.assertIn('prediction', categories)
        self.assertIn('correlation', categories)
        self.assertIn('consistency', categories)

        # Insights must be sorted descending by transparent statistical priority_score.
        scores = [item['priority_score'] for item in insights]
        self.assertEqual(scores, sorted(scores, reverse=True))

        # Every insight carries evidence, limitations, timestamp, ranking factors, and disclaimer.
        for item in insights:
            self.assertIn('evidence', item)
            self.assertIn('supporting_observations', item['evidence'])
            self.assertIn('method', item['evidence'])
            self.assertIn('priority_factors', item)
            self.assertIn('total_score', item['priority_factors'])
            self.assertIn('limitations', item)
            self.assertIn('generated_at', item)
            self.assertIn('disclaimer', item)
            self.assertNotIn('Private owner insight note XYZ', item['explanation'])
            lower_title = item['title'].lower()
            self.assertNotIn('diagnosis', lower_title)
            self.assertNotIn('emergency', lower_title)
            self.assertNotIn('disease', lower_title)

        # Experimental ML forecast reference is explicitly separated from actual observations.
        pred_insight = next(i for i in insights if i['category'] == 'prediction')
        self.assertTrue(pred_insight['is_experimental'])
        self.assertFalse(pred_insight['is_actual_observation'])
        self.assertIsNotNone(pred_insight['evidence'].get('model_version'))

        # Outlier insight ranks above insufficient data.
        outlier_insight = next(i for i in insights if i['classification'] == 'statistical_outlier')
        insufficient_items = [i for i in insights if i['classification'] == 'insufficient_data']
        if insufficient_items:
            self.assertGreater(outlier_insight['priority_score'], insufficient_items[0]['priority_score'])

    def test_insight_history_sync_filtering_dismiss_review_and_account_deletion(self):
        self._seed_rich_owner_data()
        bundle = build_personalized_insights(self.owner)

        created_first = sync_user_insights(self.owner, bundle)
        self.assertGreater(created_first, 0)
        count_after_first = HealthInsightRecord.objects.filter(user=self.owner).count()

        # Re-sync deduplicates and increments occurrence_count for active insights.
        created_second = sync_user_insights(self.owner, bundle)
        self.assertEqual(created_second, 0)
        self.assertEqual(
            HealthInsightRecord.objects.filter(user=self.owner).count(),
            count_after_first,
        )
        sample = HealthInsightRecord.objects.filter(user=self.owner).first()
        self.assertEqual(sample.occurrence_count, 2)

        # Unauthenticated blocked.
        self.assertEqual(self.client.get(reverse('ai_engine:dashboard')).status_code, 302)
        self.assertEqual(self.client.get(reverse('ai_engine:api')).status_code, 302)

        # CSRF & POST-only enforced on action endpoint.
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        action_url = reverse('ai_engine:action', args=[sample.pk])
        self.assertEqual(csrf_client.get(action_url).status_code, 405)
        self.assertEqual(csrf_client.post(action_url, {'action': 'dismiss'}).status_code, 403)

        # Cross-user isolation: other user cannot dismiss or view owner's insights.
        other_client = Client()
        other_client.force_login(self.other)
        self.assertEqual(other_client.post(action_url, {'action': 'dismiss'}).status_code, 404)
        other_api = other_client.get(reverse('ai_engine:api'))
        self.assertEqual(other_api.status_code, 200)
        self.assertEqual(other_api.json()['total_count'], 0)

        # Owner can filter, review, dismiss, and re-sync preserves dismissed status.
        self.client.force_login(self.owner)
        dash_resp = self.client.get(reverse('ai_engine:dashboard'))
        self.assertEqual(dash_resp.status_code, 200)
        self.assertIn('no-store', dash_resp['Cache-Control'])
        self.assertEqual(dash_resp['X-Content-Type-Options'], 'nosniff')
        self.assertContains(dash_resp, 'Personalized Health Insights')
        self.assertNotContains(dash_resp, 'Private owner insight note XYZ')

        filtered_resp = self.client.get(
            reverse('ai_engine:dashboard'),
            {'category': 'anomaly', 'status': 'active'},
        )
        self.assertEqual(filtered_resp.status_code, 200)
        for rec in filtered_resp.context['history_records']:
            self.assertEqual(rec.category, 'anomaly')

        api_resp = self.client.get(reverse('ai_engine:api'), {'category': 'trend'})
        self.assertEqual(api_resp.status_code, 200)
        self.assertIn('no-store', api_resp['Cache-Control'])
        self.assertTrue(all(i['category'] == 'trend' for i in api_resp.json()['insights']))

        dismiss_resp = self.client.post(action_url, {'action': 'dismiss'}, follow=True)
        self.assertEqual(dismiss_resp.status_code, 200)
        sample.refresh_from_db()
        self.assertEqual(sample.status, HealthInsightRecord.Status.DISMISSED)

        # Re-sync must preserve dismissed status.
        sync_user_insights(self.owner, bundle)
        sample.refresh_from_db()
        self.assertEqual(sample.status, HealthInsightRecord.Status.DISMISSED)

        # Mark reviewed works.
        review_resp = self.client.post(action_url, {'action': 'review'}, follow=True)
        self.assertEqual(review_resp.status_code, 200)
        sample.refresh_from_db()
        self.assertEqual(sample.status, HealthInsightRecord.Status.REVIEWED)

        # Main /dashboard/ integrates Personalized Health Insights cleanly.
        main_dash = self.client.get(reverse('accounts:dashboard'))
        self.assertEqual(main_dash.status_code, 200)
        self.assertContains(main_dash, 'Personalized health insights')
        self.assertContains(main_dash, 'Open insights workspace')
        self.assertNotContains(main_dash, 'Private owner insight note XYZ')

        # Account deletion removes all user-owned HealthInsightRecord rows cleanly.
        owner_id = self.owner.pk
        delete_user_account(self.owner)
        self.assertEqual(HealthInsightRecord.objects.filter(user_id=owner_id).count(), 0)

    def test_optional_model_version_contract_and_no_template_debug_errors(self):
        import logging

        self._seed_rich_owner_data()
        bundle = build_personalized_insights(self.owner)
        insights = bundle['insights']

        # Non-ML insights must NOT gain dummy model_version keys; ML insights keep genuine versions.
        non_ml_categories = {'trend', 'period_comparison', 'correlation', 'consistency', 'data_sufficiency'}
        ml_categories = {'anomaly', 'prediction'}
        non_ml_items = [item for item in insights if item['category'] in non_ml_categories]
        ml_items = [item for item in insights if item['category'] in ml_categories]
        self.assertGreaterEqual(len(non_ml_items), 3)
        self.assertGreaterEqual(len(ml_items), 2)
        for item in non_ml_items:
            self.assertNotIn('model_version', item['evidence'])
        expected_versions = set()
        for item in ml_items:
            version = item['evidence'].get('model_version')
            self.assertTrue(version)
            expected_versions.add(version)

        # Also persist edge-case evidence rows (None, empty, whitespace) without altering real ones.
        sync_user_insights(self.owner, bundle)
        for idx, bad_val in enumerate((None, '', '   ')):
            HealthInsightRecord.objects.create(
                user=self.owner,
                fingerprint=f'edge-model-version-{idx}',
                category=HealthInsightRecord.Category.TREND,
                metric_key='heart_rate:value',
                metric_label='Heart Rate',
                unit='bpm',
                classification=HealthInsightRecord.Classification.ORDINARY,
                deviation_severity=HealthInsightRecord.DeviationSeverity.NONE,
                priority_score=1.0,
                observation_period_label='Edge test window',
                title=f'Edge insight {idx}',
                explanation='Edge case check for optional model version.',
                evidence={
                    'supporting_observations': 5,
                    'method': 'Synthetic check',
                    'model_version': bad_val,
                },
                limitations=['Synthetic test entry.'],
                status=HealthInsightRecord.Status.ACTIVE,
            )

        # Capture django.template DEBUG logs while rendering /insights/.
        records = []

        class _ListHandler(logging.Handler):
            def emit(self, record):
                records.append(record)

        tpl_logger = logging.getLogger('django.template')
        prev_level = tpl_logger.level
        handler = _ListHandler(level=logging.DEBUG)
        tpl_logger.addHandler(handler)
        tpl_logger.setLevel(logging.DEBUG)
        try:
            self.client.force_login(self.owner)
            resp = self.client.get(reverse('ai_engine:dashboard'))
        finally:
            tpl_logger.removeHandler(handler)
            tpl_logger.setLevel(prev_level)

        self.assertEqual(resp.status_code, 200)
        html = resp.content.decode('utf-8')

        # Zero template lookup exceptions (message or exc_info) during rendering.
        template_debug_errors = [
            (rec.getMessage(), str(rec.exc_info[1]) if rec.exc_info else '')
            for rec in records
            if 'Exception while resolving variable' in rec.getMessage()
            or (rec.exc_info and 'VariableDoesNotExist' in str(rec.exc_info[0]))
        ]
        self.assertEqual(template_debug_errors, [])

        # Genuine ML model versions are rendered; non-ML and blank/None entries emit no Model version tag.
        for version in expected_versions:
            self.assertIn(f'<dd><code>{version}</code></dd>', html)
        self.assertEqual(html.count('<dt>Model version</dt>'), len(ml_items))

        # Also exercise _extract_model_version helper directly on non-dict/blank inputs.
        from .views import _extract_model_version

        self.assertIsNone(_extract_model_version(None))
        self.assertIsNone(_extract_model_version([]))
        self.assertIsNone(_extract_model_version({'model_version': None}))
        self.assertIsNone(_extract_model_version({'model_version': '   '}))
        self.assertEqual(_extract_model_version({'model_version': 'v1_abc12345'}), 'v1_abc12345')

        # Presentation entries match history_records and expose explicit model_version (None when absent/blank).
        entries = resp.context['history_entries']
        history_records = resp.context['history_records']
        self.assertEqual(len(entries), len(history_records))
        for entry, rec in zip(entries, history_records):
            self.assertIs(entry['record'], rec)
            if rec.fingerprint.startswith('edge-model-version-'):
                self.assertIsNone(entry['model_version'])
            elif rec.category in non_ml_categories:
                self.assertNotIn('model_version', rec.evidence)
                self.assertIsNone(entry['model_version'])
            elif rec.category in ml_categories:
                self.assertEqual(entry['model_version'], rec.evidence['model_version'])
