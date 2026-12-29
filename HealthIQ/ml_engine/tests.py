from datetime import timedelta
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from allauth.account.models import EmailAddress
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AnonymousUser
from django.core.exceptions import PermissionDenied, ValidationError
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from accounts.services.data_lifecycle import delete_user_account
from health_records.models import HealthRecord

from .services import (
    ALGORITHM_ISOLATION_FOREST,
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    UnsafeModelArtifactError,
    build_causal_regression_features,
    chronological_train_test_split,
    detect_metric_anomalies,
    load_model_artifact,
    predict_metric_trend,
    prepare_metric_dataset,
    train_all_eligible_models,
    train_anomaly_model,
    train_regression_model,
)
from .storage import PrivateModelStorage, UnsafeModelStoragePath, owner_storage_directory


class MLTestMixin:
    def create_verified_user(self, email: str, full_name: str = 'ML Test User'):
        user = get_user_model().objects.create_user(
            email=email,
            password='ML-Strong-Password-123!',
            full_name=full_name,
        )
        EmailAddress.objects.create(
            user=user,
            email=email,
            primary=True,
            verified=True,
        )
        return user

    def create_synthetic_series(
        self,
        user,
        *,
        record_type: str = HealthRecord.RecordType.HEART_RATE,
        unit: str = HealthRecord.Unit.BPM,
        values: list[float],
        start_days_ago: int = 30,
        step_hours: int = 24,
        notes: str = 'Synthetic private note',
    ):
        now = timezone.now().replace(minute=0, second=0, microsecond=0)
        start = now - timedelta(days=start_days_ago)
        created = []
        for idx, val in enumerate(values):
            ts = start + timedelta(hours=idx * step_hours)
            if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
                systolic = int(round(val))
                diastolic = max(40, systolic - 40)
                rec = HealthRecord.objects.create(
                    user=user,
                    record_type=record_type,
                    recorded_at=ts,
                    systolic=systolic,
                    diastolic=diastolic,
                    unit=unit,
                    notes=notes,
                )
            else:
                rec = HealthRecord.objects.create(
                    user=user,
                    record_type=record_type,
                    recorded_at=ts,
                    measurement_value=Decimal(str(round(val, 2))),
                    unit=unit,
                    notes=notes,
                )
            created.append(rec)
        return created


class MLDatasetAndFeatureTests(MLTestMixin, TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.settings_override = override_settings(ML_MODELS_ROOT=Path(self.temp_dir.name))
        self.settings_override.enable()
        self.user = self.create_verified_user('ml-dataset-owner@example.test')
        self.other_user = self.create_verified_user('ml-dataset-other@example.test')

    def tearDown(self):
        self.settings_override.disable()
        self.temp_dir.cleanup()

    def test_dataset_preparation_is_owner_isolated_and_excludes_notes_and_pii(self):
        self.create_synthetic_series(
            self.user,
            values=[70 + i for i in range(6)],
            notes='Sensitive owner clinical note XYZ',
        )
        self.create_synthetic_series(
            self.other_user,
            values=[150 + i for i in range(6)],
            notes='Other user secret note ABC',
        )

        dataset = prepare_metric_dataset(self.user, 'heart_rate:value')
        self.assertEqual(dataset.observation_count, 6)
        self.assertEqual(dataset.dataframe['value'].tolist(), [70.0, 71.0, 72.0, 73.0, 74.0, 75.0])
        self.assertEqual(list(dataset.dataframe.columns), ['recorded_at', 'value', 'source_count'])

        with self.assertRaises(PermissionDenied):
            prepare_metric_dataset(AnonymousUser(), 'heart_rate:value')

    def test_dataset_separates_units_drops_invalid_and_aggregates_duplicate_timestamps(self):
        now = timezone.now().replace(minute=0, second=0, microsecond=0)
        ts_dup = now - timedelta(days=3)
        ts_early = now - timedelta(days=4)
        ts_late = now - timedelta(days=2)

        # Duplicate timestamps in °C should average cleanly; °F must stay separate.
        HealthRecord.objects.create(
            user=self.user,
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=ts_dup,
            measurement_value=Decimal('36.60'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        HealthRecord.objects.create(
            user=self.user,
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=ts_dup,
            measurement_value=Decimal('37.00'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        HealthRecord.objects.create(
            user=self.user,
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=ts_early,
            measurement_value=Decimal('36.50'),
            unit=HealthRecord.Unit.CELSIUS,
        )
        HealthRecord.objects.create(
            user=self.user,
            record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
            recorded_at=ts_late,
            measurement_value=Decimal('98.60'),
            unit=HealthRecord.Unit.FAHRENHEIT,
        )

        # Inject a corrupted DataFrame row (NaN, Inf, future timestamp) to test defensive cleaning.
        raw_df = prepare_metric_dataset(self.user, 'body_temperature:value:c').dataframe
        self.assertEqual(len(raw_df), 2)

        import pandas as pd

        corrupted = pd.DataFrame(
            [
                {'record_id': 1, 'record_type': 'body_temperature', 'recorded_at': ts_early, 'systolic': None, 'diastolic': None, 'measurement_value': 36.5, 'unit': '°C'},
                {'record_id': 2, 'record_type': 'body_temperature', 'recorded_at': ts_dup, 'systolic': None, 'diastolic': None, 'measurement_value': 36.6, 'unit': '°C'},
                {'record_id': 3, 'record_type': 'body_temperature', 'recorded_at': ts_dup, 'systolic': None, 'diastolic': None, 'measurement_value': 37.0, 'unit': '°C'},
                {'record_id': 4, 'record_type': 'body_temperature', 'recorded_at': ts_late, 'systolic': None, 'diastolic': None, 'measurement_value': float('nan'), 'unit': '°C'},
                {'record_id': 5, 'record_type': 'body_temperature', 'recorded_at': ts_late, 'systolic': None, 'diastolic': None, 'measurement_value': float('inf'), 'unit': '°C'},
                {'record_id': 6, 'record_type': 'body_temperature', 'recorded_at': now + timedelta(days=5), 'systolic': None, 'diastolic': None, 'measurement_value': 37.2, 'unit': '°C'},
                {'record_id': 7, 'record_type': 'body_temperature', 'recorded_at': ts_late, 'systolic': None, 'diastolic': None, 'measurement_value': 98.6, 'unit': '°F'},
            ]
        )

        prepared_c = prepare_metric_dataset(self.user, 'body_temperature:value:c', dataframe=corrupted)
        self.assertEqual(prepared_c.raw_record_count, 6)
        self.assertEqual(prepared_c.invalid_dropped_count, 3)
        self.assertEqual(prepared_c.duplicate_timestamp_count, 1)
        self.assertEqual(prepared_c.observation_count, 2)
        self.assertAlmostEqual(prepared_c.dataframe['value'].iloc[1], 36.8, places=4)
        self.assertTrue(prepared_c.dataframe['recorded_at'].is_monotonic_increasing)

        prepared_f = prepare_metric_dataset(self.user, 'body_temperature:value:f', dataframe=corrupted)
        self.assertEqual(prepared_f.observation_count, 1)
        self.assertAlmostEqual(prepared_f.dataframe['value'].iloc[0], 98.6, places=4)

    def test_unsupported_metric_is_rejected(self):
        with self.assertRaises(ValidationError):
            prepare_metric_dataset(self.user, 'cholesterol:ldl')

    def test_causal_features_and_chronological_split_prevent_future_leakage(self):
        values = [60.0 + i * 1.5 for i in range(14)]
        self.create_synthetic_series(self.user, values=values, start_days_ago=20)
        dataset = prepare_metric_dataset(self.user, 'heart_rate:value')

        X, y, timestamps, _ = build_causal_regression_features(dataset.dataframe)
        split = chronological_train_test_split(X, y, timestamps)

        # Strict chronological boundary: every training timestamp precedes every test timestamp.
        self.assertLess(split.train_timestamps.iloc[-1], split.test_timestamps.iloc[0])
        self.assertTrue(split.train_timestamps.is_monotonic_increasing)
        self.assertTrue(split.test_timestamps.is_monotonic_increasing)

        # Causal feature check: lag_1 at row i equals observation i-1, never y_i or future.
        self.assertAlmostEqual(float(X['lag_1'].iloc[0]), 60.0, places=5)
        self.assertAlmostEqual(float(y.iloc[0]), 61.5, places=5)

        # Mutate the final future observation and verify training features & split remain identical.
        mutated_df = dataset.dataframe.copy()
        mutated_df.loc[mutated_df.index[-1], 'value'] = 999.0
        X_mut, y_mut, ts_mut, _ = build_causal_regression_features(mutated_df)
        split_mut = chronological_train_test_split(X_mut, y_mut, ts_mut)
        self.assertTrue(split.X_train.equals(split_mut.X_train))
        self.assertTrue(split.y_train.equals(split_mut.y_train))


class MLTrainingPredictionAndPersistenceTests(MLTestMixin, TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.settings_override = override_settings(ML_MODELS_ROOT=Path(self.temp_dir.name))
        self.settings_override.enable()
        self.user = self.create_verified_user('ml-train-owner@example.test')
        self.other_user = self.create_verified_user('ml-train-other@example.test')

    def tearDown(self):
        self.settings_override.disable()
        self.temp_dir.cleanup()

    def test_insufficient_data_is_rejected_for_training_and_prediction(self):
        self.create_synthetic_series(self.user, values=[70, 72, 71, 73, 74], start_days_ago=10)

        train_result = train_regression_model(
            self.user,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertEqual(train_result['status'], 'insufficient_data')
        self.assertFalse(train_result['trained'])
        self.assertEqual(train_result['available_observations'], 5)

        pred_result = predict_metric_trend(self.user, 'heart_rate:value', horizon_days=5)
        self.assertEqual(pred_result['status'], 'insufficient_data')
        self.assertFalse(pred_result['predicted'])
        self.assertEqual(pred_result['predicted_points'], [])

    def test_linear_and_random_forest_training_evaluation_and_no_scaler_leakage(self):
        # 15 records: enough for LinearRegression (>=12), insufficient for RandomForest (>=20).
        values_15 = [95.0 + 1.2 * i for i in range(15)]
        self.create_synthetic_series(
            self.user,
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            unit=HealthRecord.Unit.MG_DL,
            values=values_15,
            start_days_ago=20,
        )

        rf_early = train_regression_model(
            self.user,
            'blood_glucose:value',
            algorithm=ALGORITHM_RANDOM_FOREST,
        )
        self.assertEqual(rf_early['status'], 'insufficient_data')
        self.assertFalse(rf_early['trained'])

        lr_result = train_regression_model(
            self.user,
            'blood_glucose:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertEqual(lr_result['status'], 'trained')
        self.assertTrue(lr_result['trained'])

        evaluation = lr_result['evaluation']
        self.assertIsNotNone(evaluation['mae'])
        self.assertIsNotNone(evaluation['rmse'])
        self.assertIsNotNone(evaluation['r2'])
        self.assertIsNotNone(evaluation['baseline_persistence_mae'])
        self.assertIsNotNone(evaluation['baseline_mean_mae'])
        self.assertFalse(evaluation['is_production_ready'])
        self.assertFalse(evaluation['is_medically_validated'])

        # Verify StandardScaler inside saved pipeline saw ONLY training samples (no test leakage).
        estimator, metadata = load_model_artifact(
            self.user,
            metric_key='blood_glucose:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        scaler = estimator.named_steps['scaler']
        self.assertEqual(int(scaler.n_samples_seen_), evaluation['train_sample_count'])

        # Verify raw dataset values/notes/emails are not persisted inside metadata.json.
        owner_dir = Path(self.temp_dir.name) / owner_storage_directory(self.user.pk)
        meta_file = owner_dir / 'blood_glucose_mg_dl' / metadata['version_id'] / 'metadata.json'
        raw_meta_text = meta_file.read_text(encoding='utf-8')
        self.assertNotIn('ml-train-owner@example.test', raw_meta_text)
        self.assertNotIn('Synthetic private note', raw_meta_text)

        # Add 7 more records (total 22 >= 20) so Random Forest becomes eligible too.
        self.create_synthetic_series(
            self.user,
            record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
            unit=HealthRecord.Unit.MG_DL,
            values=[114.0 + 0.8 * i for i in range(7)],
            start_days_ago=5,
            step_hours=12,
        )
        rf_result = train_regression_model(
            self.user,
            'blood_glucose:value',
            algorithm=ALGORITHM_RANDOM_FOREST,
        )
        self.assertEqual(rf_result['status'], 'trained')
        self.assertTrue(rf_result['trained'])
        self.assertFalse(rf_result['evaluation']['is_production_ready'])

    def test_prediction_generation_distinguishes_observations_and_respects_uncertainty_rules(self):
        # 12 records: 11 feature rows -> 8 train, 3 test.
        values = [110.0 + (i * 0.7) + (0.5 if i % 2 == 0 else -0.4) for i in range(12)]
        self.create_synthetic_series(
            self.user,
            record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
            unit=HealthRecord.Unit.MMHG,
            values=values,
            start_days_ago=18,
        )

        # Un-trained model must not fabricate predictions.
        before_train = predict_metric_trend(self.user, 'blood_pressure:systolic', horizon_days=4)
        self.assertEqual(before_train['status'], 'model_not_trained')
        self.assertFalse(before_train['predicted'])

        train_regression_model(
            self.user,
            'blood_pressure:systolic',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        prediction = predict_metric_trend(
            self.user,
            'blood_pressure:systolic',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
            horizon_days=4,
        )
        self.assertEqual(prediction['status'], 'ok')
        self.assertTrue(prediction['predicted'])
        self.assertTrue(prediction['is_experimental_estimate'])
        self.assertEqual(prediction['unit'], 'mmHg')
        self.assertEqual(len(prediction['historical_points']), 12)
        self.assertEqual(len(prediction['predicted_points']), 4)
        self.assertTrue(all(not p['is_estimate'] for p in prediction['historical_points']))
        self.assertTrue(all(p['is_estimate'] for p in prediction['predicted_points']))
        self.assertTrue(prediction['uncertainty_available'])
        self.assertIsNotNone(prediction['predicted_points'][0]['lower_bound'])
        self.assertIsNotNone(prediction['predicted_points'][0]['upper_bound'])
        self.assertIn('Experimental estimate', prediction['disclaimer'])

        # Constant target series -> zero residual std -> uncertainty bounds must be omitted.
        self.create_synthetic_series(
            self.other_user,
            record_type=HealthRecord.RecordType.HEART_RATE,
            unit=HealthRecord.Unit.BPM,
            values=[72.0] * 12,
            start_days_ago=15,
        )
        const_train = train_regression_model(
            self.other_user,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertIsNone(const_train['evaluation']['r2'])
        self.assertFalse(const_train['evaluation']['uncertainty_justified'])
        const_pred = predict_metric_trend(self.other_user, 'heart_rate:value', horizon_days=3)
        self.assertTrue(const_pred['predicted'])
        self.assertFalse(const_pred['uncertainty_available'])
        self.assertIsNone(const_pred['predicted_points'][0]['lower_bound'])

        with self.assertRaises(ValidationError):
            predict_metric_trend(self.user, 'blood_pressure:systolic', horizon_days=0)
        with self.assertRaises(ValidationError):
            predict_metric_trend(self.user, 'blood_pressure:systolic', horizon_days=30)

    def test_artifact_tampering_path_traversal_and_cross_user_loading_are_blocked(self):
        self.create_synthetic_series(
            self.user,
            values=[70.0 + (i % 3) for i in range(14)],
            start_days_ago=20,
        )
        trained = train_regression_model(
            self.user,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        version_id = trained['version_id']

        # Storage never exposes public URLs.
        storage = PrivateModelStorage()
        with self.assertRaises(ValueError):
            storage.url('anything')

        # Cross-user loading fails (other user has no artifact).
        with self.assertRaises(FileNotFoundError):
            load_model_artifact(
                self.other_user,
                metric_key='heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
            )

        # Invalid version_id path traversal fails before touching disk.
        with self.assertRaises(UnsafeModelArtifactError):
            load_model_artifact(
                self.user,
                metric_key='heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
                version_id='../../etc/passwd',
            )

        # Tampering with saved .joblib bytes must fail HMAC/SHA-256 BEFORE joblib.load runs.
        owner_dir = Path(self.temp_dir.name) / owner_storage_directory(self.user.pk)
        joblib_path = owner_dir / 'heart_rate_bpm' / version_id / 'model.joblib'
        joblib_path.write_bytes(b'corrupted-or-untrusted-pickle-payload')

        with patch('ml_engine.services.persistence.joblib.load') as mock_load:
            with self.assertRaises(UnsafeModelArtifactError):
                load_model_artifact(
                    self.user,
                    metric_key='heart_rate:value',
                    algorithm=ALGORITHM_LINEAR_REGRESSION,
                )
            mock_load.assert_not_called()

        # Prediction service also reports artifact_rejected without calling joblib.load or fabricating.
        pred = predict_metric_trend(self.user, 'heart_rate:value')
        self.assertEqual(pred['status'], 'artifact_rejected')
        self.assertFalse(pred['predicted'])


class MLAnomalyDetectionTests(MLTestMixin, TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.settings_override = override_settings(ML_MODELS_ROOT=Path(self.temp_dir.name))
        self.settings_override.enable()
        self.user = self.create_verified_user('ml-anom-owner@example.test')

    def tearDown(self):
        self.settings_override.disable()
        self.temp_dir.cleanup()

    def test_isolation_forest_flags_statistical_outlier_with_explainable_non_clinical_output(self):
        # 14 normal observations around 70-74 BPM and 1 sharp statistical spike at 142 BPM.
        values = [70.0, 72.0, 71.0, 73.0, 72.0, 71.0, 74.0, 72.0, 142.0, 71.0, 72.0, 73.0, 70.0, 72.0]
        self.create_synthetic_series(self.user, values=values, start_days_ago=20)

        train_outcome = train_anomaly_model(self.user, 'heart_rate:value')
        self.assertTrue(train_outcome['trained'])

        result = detect_metric_anomalies(self.user, 'heart_rate:value')
        self.assertEqual(result['status'], 'ok')
        self.assertTrue(result['available'])
        self.assertGreaterEqual(result['anomaly_count'], 1)
        flagged_values = [item['value'] for item in result['observations']]
        self.assertIn(142.0, flagged_values)

        top_outlier = next(item for item in result['observations'] if item['value'] == 142.0)
        self.assertEqual(top_outlier['label'], 'Statistical outlier')
        self.assertIn('historical median', top_outlier['explanation'])
        self.assertNotIn('emergency', top_outlier['explanation'].lower())
        self.assertNotIn('diagnosis', top_outlier['explanation'].lower())

    def test_anomaly_detection_handles_insufficient_data_and_zero_variance(self):
        self.create_synthetic_series(self.user, values=[72.0, 73.0, 71.0], start_days_ago=5)
        insufficient = detect_metric_anomalies(self.user, 'heart_rate:value')
        self.assertEqual(insufficient['status'], 'insufficient_data')
        self.assertFalse(insufficient['available'])

        other = self.create_verified_user('ml-anom-const@example.test')
        self.create_synthetic_series(other, values=[72.0] * 14, start_days_ago=20)
        const_res = detect_metric_anomalies(other, 'heart_rate:value')
        self.assertEqual(const_res['status'], 'insufficient_variance')
        self.assertFalse(const_res['available'])


class MLViewsSecurityAndIntegrationTests(MLTestMixin, TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.settings_override = override_settings(ML_MODELS_ROOT=Path(self.temp_dir.name))
        self.settings_override.enable()
        self.owner = self.create_verified_user('ml-web-owner@example.test', full_name='ML Owner')
        self.other = self.create_verified_user('ml-web-other@example.test', full_name='ML Other')

    def tearDown(self):
        self.settings_override.disable()
        self.temp_dir.cleanup()

    def test_ml_endpoints_require_authentication(self):
        for url in (
            reverse('ml_engine:dashboard'),
            reverse('ml_engine:train'),
            reverse('ml_engine:predict') + '?metric_key=heart_rate:value',
            reverse('ml_engine:anomalies') + '?metric_key=heart_rate:value',
        ):
            response = self.client.get(url)
            self.assertEqual(response.status_code, 302)
            self.assertIn(reverse('login'), response['Location'])

    def test_train_requires_post_and_csrf(self):
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)

        get_resp = csrf_client.get(reverse('ml_engine:train'))
        self.assertEqual(get_resp.status_code, 405)

        no_csrf_post = csrf_client.post(
            reverse('ml_engine:train'),
            {'metric_key': 'all', 'algorithm': 'all'},
        )
        self.assertEqual(no_csrf_post.status_code, 403)

    def test_invalid_metric_and_horizon_parameters_are_rejected(self):
        self.client.force_login(self.owner)

        bad_dash = self.client.get(
            reverse('ml_engine:dashboard'),
            {'metric_key': 'unsupported:metric', 'horizon_days': '999'},
        )
        self.assertEqual(bad_dash.status_code, 400)

        bad_train = self.client.post(
            reverse('ml_engine:train'),
            {'metric_key': 'bad_metric', 'algorithm': 'linear_regression'},
        )
        self.assertEqual(bad_train.status_code, 400)

        bad_predict = self.client.get(
            reverse('ml_engine:predict'),
            {'metric_key': 'bad_metric', 'horizon_days': '7'},
        )
        self.assertEqual(bad_predict.status_code, 400)
        self.assertFalse(bad_predict.json()['predicted'])

        bad_horizon = self.client.get(
            reverse('ml_engine:predict'),
            {'metric_key': 'heart_rate:value', 'horizon_days': '30'},
        )
        self.assertEqual(bad_horizon.status_code, 400)

        bad_anom = self.client.get(
            reverse('ml_engine:anomalies'),
            {'metric_key': 'bad_metric'},
        )
        self.assertEqual(bad_anom.status_code, 400)

    def test_end_to_end_ml_workflow_user_isolation_and_dashboard_integration(self):
        self.create_synthetic_series(
            self.owner,
            record_type=HealthRecord.RecordType.HEART_RATE,
            unit=HealthRecord.Unit.BPM,
            values=[68, 70, 71, 69, 72, 73, 71, 74, 130, 75, 73, 74, 76, 75],
            start_days_ago=20,
            notes='Owner private ML note',
        )
        self.create_synthetic_series(
            self.other,
            record_type=HealthRecord.RecordType.HEART_RATE,
            unit=HealthRecord.Unit.BPM,
            values=[90, 91, 92, 93, 94],
            start_days_ago=10,
            notes='Other private ML note',
        )

        self.client.force_login(self.owner)
        train_resp = self.client.post(
            reverse('ml_engine:train'),
            {'metric_key': 'all', 'algorithm': 'all'},
            follow=True,
        )
        self.assertEqual(train_resp.status_code, 200)
        self.assertIn('no-store', train_resp['Cache-Control'])
        self.assertEqual(train_resp['X-Content-Type-Options'], 'nosniff')
        self.assertContains(train_resp, 'Experimental ML Insights')
        self.assertContains(train_resp, 'ml-prediction-chart-heart_rate_bpm')
        self.assertContains(train_resp, 'Statistical outlier')
        self.assertContains(train_resp, 'Model limitations')
        self.assertNotContains(train_resp, 'Owner private ML note')
        self.assertNotContains(train_resp, 'Other private ML note')

        predict_resp = self.client.get(
            reverse('ml_engine:predict'),
            {'metric_key': 'heart_rate:value', 'horizon_days': '5'},
        )
        self.assertEqual(predict_resp.status_code, 200)
        predict_json = predict_resp.json()
        self.assertTrue(predict_json['predicted'])
        self.assertTrue(predict_json['is_experimental_estimate'])
        self.assertEqual(len(predict_json['predicted_points']), 5)

        anom_resp = self.client.get(
            reverse('ml_engine:anomalies'),
            {'metric_key': 'heart_rate:value'},
        )
        self.assertEqual(anom_resp.status_code, 200)
        anom_json = anom_resp.json()
        self.assertTrue(anom_json['available'])
        self.assertGreaterEqual(anom_json['anomaly_count'], 1)

        # Dashboard integration renders ML summary and chart without leaking other user's data.
        dash_resp = self.client.get(reverse('accounts:dashboard'))
        self.assertEqual(dash_resp.status_code, 200)
        self.assertContains(dash_resp, 'Local ML status, forecasts &amp; outlier summary')
        self.assertContains(dash_resp, 'Open ML workspace')

        # Other user is isolated: cannot access owner's trained model or predictions.
        other_client = Client()
        other_client.force_login(self.other)
        other_ml = other_client.get(reverse('ml_engine:dashboard'))
        self.assertEqual(other_ml.status_code, 200)
        self.assertEqual(other_ml.context['ml_overview']['trained_regression_count'], 0)

        other_predict = other_client.get(
            reverse('ml_engine:predict'),
            {'metric_key': 'heart_rate:value', 'horizon_days': '5'},
        )
        self.assertEqual(other_predict.status_code, 200)
        self.assertFalse(other_predict.json()['predicted'])
        self.assertEqual(other_predict.json()['status'], 'insufficient_data')

        # Account deletion removes only the deleted user's private ML storage directory.
        owner_ml_dir = Path(self.temp_dir.name) / owner_storage_directory(self.owner.pk)
        self.assertTrue(owner_ml_dir.exists())
        delete_user_account(self.owner)
        self.assertFalse(owner_ml_dir.exists())

    def test_version_retention_cap_and_owner_hash_mismatch_rejection(self):
        self.create_synthetic_series(
            self.owner,
            values=[70.0 + i for i in range(14)],
            start_days_ago=20,
        )
        # Train 7 times; retention cap is 5 versions per metric+algorithm.
        version_ids = []
        for _ in range(7):
            outcome = train_regression_model(
                self.owner,
                'heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
            )
            version_ids.append(outcome['version_id'])

        metric_dir = (
            Path(self.temp_dir.name)
            / owner_storage_directory(self.owner.pk)
            / 'heart_rate_bpm'
        )
        registry = json.loads((metric_dir / 'registry.json').read_text(encoding='utf-8'))
        retained_versions = [
            item['version_id']
            for item in registry['algorithms'][ALGORITHM_LINEAR_REGRESSION]['versions']
        ]
        self.assertEqual(len(retained_versions), 5)
        self.assertFalse((metric_dir / version_ids[0]).exists())
        self.assertTrue((metric_dir / version_ids[-1]).exists())

        # Corrupt owner_hash inside active metadata.json and verify load_model_artifact rejects it.
        active_meta_path = metric_dir / version_ids[-1] / 'metadata.json'
        meta = json.loads(active_meta_path.read_text(encoding='utf-8'))
        meta['owner_hash'] = owner_storage_directory(self.other.pk)
        active_meta_path.write_text(json.dumps(meta), encoding='utf-8')

        with self.assertRaises(UnsafeModelArtifactError):
            load_model_artifact(
                self.owner,
                metric_key='heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
            )


class Phase10LifecycleReliabilityAndMonitoringTests(MLTestMixin, TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.settings_override = override_settings(ML_MODELS_ROOT=Path(self.temp_dir.name))
        self.settings_override.enable()
        self.owner = self.create_verified_user('p10-owner@example.test', full_name='Phase 10 Owner')
        self.other = self.create_verified_user('p10-other@example.test', full_name='Phase 10 Other')

    def tearDown(self):
        self.settings_override.disable()
        self.temp_dir.cleanup()

    def test_model_versioning_safe_replacement_rollback_and_retirement(self):
        self.create_synthetic_series(
            self.owner,
            values=[70.0 + (i * 0.6) + (0.4 if i % 2 == 0 else -0.3) for i in range(14)],
            start_days_ago=20,
        )
        from .services import (
            ModelLifecycleError,
            list_model_version_history,
            retire_model_version,
            rollback_model_version,
        )

        first = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        second = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        v1 = first['version_id']
        v2 = second['version_id']
        self.assertNotEqual(v1, v2)

        history = list_model_version_history(
            self.owner,
            'heart_rate:value',
            ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertEqual(history['active_version'], v2)
        self.assertEqual(len(history['versions']), 2)
        v1_entry = next(v for v in history['versions'] if v['version_id'] == v1)
        v2_entry = next(v for v in history['versions'] if v['version_id'] == v2)
        self.assertEqual(v2_entry['lifecycle_status'], 'active')
        self.assertEqual(v1_entry['lifecycle_status'], 'verified')
        self.assertTrue(v1_entry['can_rollback'])
        self.assertEqual(v1_entry['replaced_by'], v2)

        # Other user cannot roll back or retire owner's version.
        with self.assertRaises(ModelLifecycleError):
            rollback_model_version(
                self.other,
                metric_key='heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
                target_version_id=v1,
            )
        with self.assertRaises(ModelLifecycleError):
            retire_model_version(
                self.other,
                metric_key='heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
                target_version_id=v2,
            )

        # Safe rollback to verified v1.
        rb = rollback_model_version(
            self.owner,
            metric_key='heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
            target_version_id=v1,
        )
        self.assertEqual(rb['status'], 'rolled_back')
        self.assertEqual(rb['active_version'], v1)
        self.assertEqual(rb['previous_version'], v2)

        pred_after_rb = predict_metric_trend(self.owner, 'heart_rate:value', horizon_days=3)
        self.assertEqual(pred_after_rb['status'], 'ok')
        self.assertEqual(pred_after_rb['model_version'], v1)

        # Controlled retirement of active v1 clears active_version and rejects rollback to retired v1.
        retired = retire_model_version(
            self.owner,
            metric_key='heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
            target_version_id=v1,
            reason='Superseded by review.',
        )
        self.assertEqual(retired['status'], 'retired')
        self.assertTrue(retired['was_active'])
        self.assertIsNone(retired['active_version'])

        pred_after_retire = predict_metric_trend(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
            horizon_days=3,
        )
        self.assertEqual(pred_after_retire['status'], 'model_retired')
        self.assertFalse(pred_after_retire['predicted'])

        with self.assertRaises(ModelLifecycleError):
            rollback_model_version(
                self.owner,
                metric_key='heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
                target_version_id=v1,
            )

    def test_concurrent_training_lock_and_stale_lock_recovery(self):
        from concurrent.futures import ThreadPoolExecutor
        from datetime import datetime, timezone as dt_timezone
        from .services.persistence import (
            _training_lock_relative_path,
            list_model_version_history,
        )
        from .storage import resolve_model_storage_path

        self.create_synthetic_series(
            self.owner,
            values=[70.0 + i for i in range(14)],
            start_days_ago=20,
        )
        storage = PrivateModelStorage()
        lock_rel = _training_lock_relative_path(
            self.owner,
            'heart_rate_bpm',
            ALGORITHM_LINEAR_REGRESSION,
        )
        lock_path = resolve_model_storage_path(storage, lock_rel)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        # Active fresh lock blocks duplicate training cleanly.
        lock_path.write_text(
            json.dumps({
                'token': 'active-token',
                'pid': 12345,
                'started_at': datetime.now(dt_timezone.utc).isoformat(),
            }),
            encoding='utf-8',
        )
        blocked = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertEqual(blocked['status'], 'training_in_progress')
        self.assertFalse(blocked['trained'])

        # Stale lock (simulating crashed/interrupted run) is recovered & logged.
        old_time = (datetime.now(dt_timezone.utc) - timedelta(hours=2)).isoformat()
        lock_path.write_text(
            json.dumps({'token': 'stale-token', 'pid': 99999, 'started_at': old_time}),
            encoding='utf-8',
        )
        recovered = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertTrue(recovered['trained'])
        self.assertTrue(recovered['recovered_stale_lock'])
        history = list_model_version_history(
            self.owner,
            'heart_rate:value',
            ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertTrue(any(f['status'] == 'interrupted' for f in history['failed_attempts']))

        # Concurrent training threads never corrupt registry.json.
        # Pre-fetch the dataframe to avoid SQLite in-memory test DB thread locking.
        from analytics_engine.services.records import get_user_records_dataframe

        shared_df = get_user_records_dataframe(self.owner)

        def _run_train(_):
            return train_regression_model(
                self.owner,
                'heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
                dataframe=shared_df,
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_run_train, range(4)))
        self.assertTrue(any(r['trained'] for r in results))
        self.assertTrue(
            all(r['status'] in {'trained', 'training_in_progress'} for r in results)
        )
        registry_path = lock_path.parent / 'registry.json'
        registry_data = json.loads(registry_path.read_text(encoding='utf-8'))
        self.assertIn(ALGORITHM_LINEAR_REGRESSION, registry_data['algorithms'])

    def test_failed_replacement_and_interrupted_training_preserve_verified_model(self):
        from .services import list_model_version_history

        self.create_synthetic_series(
            self.owner,
            values=[70.0 + (i * 0.5) for i in range(14)],
            start_days_ago=20,
        )
        baseline = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertTrue(baseline['trained'])
        v1 = baseline['version_id']

        # Force atomic save failure during replacement; v1 must remain active & usable.
        with patch(
            'ml_engine.services.persistence.joblib.dump',
            side_effect=OSError('Simulated disk failure'),
        ):
            failed = train_regression_model(
                self.owner,
                'heart_rate:value',
                algorithm=ALGORITHM_LINEAR_REGRESSION,
            )
        self.assertEqual(failed['status'], 'training_failed')
        self.assertFalse(failed['trained'])

        # Force interrupted training; v1 still remains active & usable.
        with patch(
            'ml_engine.services.training.Pipeline.fit',
            side_effect=KeyboardInterrupt(),
        ):
            with self.assertRaises(KeyboardInterrupt):
                train_regression_model(
                    self.owner,
                    'heart_rate:value',
                    algorithm=ALGORITHM_LINEAR_REGRESSION,
                )

        pred = predict_metric_trend(self.owner, 'heart_rate:value', horizon_days=3)
        self.assertEqual(pred['status'], 'ok')
        self.assertEqual(pred['model_version'], v1)

        history = list_model_version_history(
            self.owner,
            'heart_rate:value',
            ALGORITHM_LINEAR_REGRESSION,
        )
        statuses = {item['status'] for item in history['failed_attempts']}
        self.assertIn('training_failed', statuses)
        self.assertIn('interrupted', statuses)

        # Ensure no orphaned tmp_*.joblib files remain.
        metric_dir = (
            Path(self.temp_dir.name)
            / owner_storage_directory(self.owner.pk)
            / 'heart_rate_bpm'
        )
        self.assertEqual(list(metric_dir.rglob('tmp_*.joblib')), [])

    def test_metadata_validation_compatibility_and_raw_data_prohibition(self):
        from .services import check_model_compatibility, validate_model_metadata

        owner_hash = owner_storage_directory(self.owner.pk)
        bad_meta = {
            'version_id': '20261230T000000Z_abcdef12',
            'owner_hash': owner_hash,
            'metric_key': 'heart_rate:value',
            'unit': 'bpm',
            'algorithm': ALGORITHM_LINEAR_REGRESSION,
            'estimator_class': 'LinearRegression',
            'feature_schema_version': '1.0',
            'created_at': timezone.now().isoformat(),
            'artifact_filename': 'model.joblib',
            'artifact_sha256': 'a' * 64,
            'artifact_hmac': 'b' * 64,
            'raw_records': [{'value': 72}],
        }
        with self.assertRaises(UnsafeModelArtifactError):
            validate_model_metadata(
                bad_meta,
                expected_owner_hash=owner_hash,
                expected_metric_key='heart_rate:value',
                expected_unit='bpm',
                expected_algorithm=ALGORITHM_LINEAR_REGRESSION,
            )

        # Missing required fields rejected.
        with self.assertRaises(UnsafeModelArtifactError):
            validate_model_metadata(
                {'version_id': '20261230T000000Z_abcdef12'},
                expected_owner_hash=owner_hash,
                expected_metric_key='heart_rate:value',
                expected_unit='bpm',
                expected_algorithm=ALGORITHM_LINEAR_REGRESSION,
            )

        # Feature schema mismatch detected cleanly.
        incompatible = check_model_compatibility(
            {
                'feature_schema_version': '99.0',
                'unit': 'mmHg',
                'feature_names': ['unexpected_feature'],
                'estimator_class': 'OtherEstimator',
                'sklearn_version': '0.1.0',
            },
            metric_key='heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertFalse(incompatible['compatible'])
        self.assertGreaterEqual(len(incompatible['issues']), 3)

    def test_stale_model_detection_and_actual_vs_predicted_evaluation(self):
        self.create_synthetic_series(
            self.owner,
            values=[70.0 + (i * 0.8) + (0.5 if i % 2 == 0 else -0.4) for i in range(16)],
            start_days_ago=25,
        )
        trained = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )
        self.assertTrue(trained['trained'])
        evaluation = trained['evaluation']
        self.assertEqual(evaluation['validation_method'], 'chronological_holdout')
        self.assertIn('evaluated_at', evaluation)
        self.assertEqual(evaluation['model_version'], trained['version_id'])
        self.assertEqual(len(evaluation['baseline_comparison']), 3)
        self.assertTrue(evaluation['small_dataset_warning'])
        self.assertFalse(evaluation['is_production_ready'])
        self.assertIn('not clinical confidence intervals', evaluation['interval_disclaimer'].lower())

        pred = predict_metric_trend(self.owner, 'heart_rate:value', horizon_days=4)
        self.assertEqual(pred['status'], 'ok')
        self.assertFalse(pred['is_clinical_confidence_interval'])
        self.assertGreaterEqual(len(pred['actual_vs_predicted']), 1)
        self.assertFalse(pred['freshness']['is_stale'])

        # Add 6 newer records (>= threshold 5) -> model becomes stale cleanly.
        self.create_synthetic_series(
            self.owner,
            values=[84.0 + i for i in range(6)],
            start_days_ago=3,
            step_hours=6,
        )
        stale_pred = predict_metric_trend(self.owner, 'heart_rate:value', horizon_days=4)
        self.assertEqual(stale_pred['status'], 'ok')
        self.assertTrue(stale_pred['freshness']['is_stale'])
        self.assertGreaterEqual(stale_pred['freshness']['new_observations_since_training'], 5)

        # Verify raw observations were NOT persisted inside metadata.json.
        metric_dir = (
            Path(self.temp_dir.name)
            / owner_storage_directory(self.owner.pk)
            / 'heart_rate_bpm'
        )
        meta_text = (metric_dir / trained['version_id'] / 'metadata.json').read_text(encoding='utf-8')
        self.assertNotIn('raw_records', meta_text)
        self.assertNotIn('Synthetic private note', meta_text)

    def test_anomaly_history_is_owner_scoped_minimal_and_deduplicated(self):
        from .services import get_anomaly_history

        values = [70.0, 71.0, 72.0, 71.0, 70.0, 72.0, 71.0, 148.0, 70.0, 71.0, 72.0, 71.0, 70.0, 72.0]
        self.create_synthetic_series(
            self.owner,
            values=values,
            start_days_ago=20,
            notes='Sensitive private anomaly note ZZZ',
        )
        train_anomaly_model(self.owner, 'heart_rate:value')
        first = detect_metric_anomalies(self.owner, 'heart_rate:value')
        second = detect_metric_anomalies(self.owner, 'heart_rate:value')

        self.assertTrue(first['available'])
        self.assertGreaterEqual(first['history_count'], 1)
        # Running twice with the same model version must deduplicate history.
        self.assertEqual(first['history_count'], second['history_count'])

        owner_history = get_anomaly_history(self.owner, 'heart_rate:value')
        other_history = get_anomaly_history(self.other, 'heart_rate:value')
        self.assertGreaterEqual(len(owner_history), 1)
        self.assertEqual(other_history, [])

        raw_history_path = (
            Path(self.temp_dir.name)
            / owner_storage_directory(self.owner.pk)
            / 'heart_rate_bpm'
            / 'anomaly_history.json'
        )
        raw_text = raw_history_path.read_text(encoding='utf-8')
        self.assertNotIn('Sensitive private anomaly note ZZZ', raw_text)
        self.assertNotIn('p10-owner@example.test', raw_text)

    def test_lifecycle_endpoints_auth_csrf_and_dashboard_rendering(self):
        self.create_synthetic_series(
            self.owner,
            values=[70.0 + (i * 0.6) + (0.3 if i % 2 == 0 else -0.3) for i in range(15)],
            start_days_ago=22,
        )
        v1 = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )['version_id']
        v2 = train_regression_model(
            self.owner,
            'heart_rate:value',
            algorithm=ALGORITHM_LINEAR_REGRESSION,
        )['version_id']

        # Unauthenticated blocked.
        for url in (
            reverse('ml_engine:versions') + '?metric_key=heart_rate:value&algorithm=linear_regression',
            reverse('ml_engine:rollback'),
            reverse('ml_engine:retire'),
        ):
            resp = self.client.get(url)
            self.assertEqual(resp.status_code, 302)

        # CSRF & POST-only enforced on rollback and retire.
        csrf_client = Client(enforce_csrf_checks=True)
        csrf_client.force_login(self.owner)
        self.assertEqual(csrf_client.get(reverse('ml_engine:rollback')).status_code, 405)
        self.assertEqual(csrf_client.get(reverse('ml_engine:retire')).status_code, 405)
        self.assertEqual(
            csrf_client.post(
                reverse('ml_engine:rollback'),
                {
                    'metric_key': 'heart_rate:value',
                    'algorithm': ALGORITHM_LINEAR_REGRESSION,
                    'version_id': v1,
                },
            ).status_code,
            403,
        )
        self.assertEqual(
            csrf_client.post(
                reverse('ml_engine:retire'),
                {
                    'metric_key': 'heart_rate:value',
                    'algorithm': ALGORITHM_LINEAR_REGRESSION,
                    'version_id': v2,
                },
            ).status_code,
            403,
        )

        # Authenticated owner can query versions, render dashboard with AVP + lifecycle UI, roll back & retire.
        self.client.force_login(self.owner)
        ver_resp = self.client.get(
            reverse('ml_engine:versions'),
            {'metric_key': 'heart_rate:value', 'algorithm': ALGORITHM_LINEAR_REGRESSION},
        )
        self.assertEqual(ver_resp.status_code, 200)
        self.assertIn('no-store', ver_resp['Cache-Control'])
        ver_json = ver_resp.json()
        self.assertEqual(ver_json['active_version'], v2)
        self.assertEqual(len(ver_json['versions']), 2)

        dash_resp = self.client.get(reverse('ml_engine:dashboard'))
        self.assertEqual(dash_resp.status_code, 200)
        self.assertContains(dash_resp, 'ml-avp-chart-heart_rate_bpm')
        self.assertContains(dash_resp, 'Model version history')
        self.assertContains(dash_resp, 'Actual vs. predicted')
        self.assertContains(dash_resp, 'not clinical confidence intervals')

        rb_resp = self.client.post(
            reverse('ml_engine:rollback'),
            {
                'metric_key': 'heart_rate:value',
                'algorithm': ALGORITHM_LINEAR_REGRESSION,
                'version_id': v1,
            },
            follow=True,
        )
        self.assertEqual(rb_resp.status_code, 200)
        self.assertContains(rb_resp, f'Rolled back')

        retire_resp = self.client.post(
            reverse('ml_engine:retire'),
            {
                'metric_key': 'heart_rate:value',
                'algorithm': ALGORITHM_LINEAR_REGRESSION,
                'version_id': v1,
                'reason': 'Testing retirement',
            },
            follow=True,
        )
        self.assertEqual(retire_resp.status_code, 200)
        self.assertContains(retire_resp, 'Retired')
