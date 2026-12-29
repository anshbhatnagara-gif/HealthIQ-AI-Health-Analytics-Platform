from typing import Any

import pandas as pd
from django.contrib.auth.base_user import AbstractBaseUser
from django.core.exceptions import PermissionDenied

from .anomaly import detect_metric_anomalies
from .charts import build_actual_vs_predicted_chart, build_ml_prediction_chart
from .constants import (
    ALGORITHM_ISOLATION_FOREST,
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    ALL_ALGORITHMS,
    ANOMALY_DETECTION_DISCLAIMER,
    DEFAULT_PREDICTION_HORIZON_DAYS,
    EXPERIMENTAL_PREDICTION_DISCLAIMER,
    INTERVAL_DISCLAIMER,
    MIN_OBSERVATIONS_ANOMALY,
    MIN_OBSERVATIONS_LINEAR,
    MIN_OBSERVATIONS_RANDOM_FOREST,
    MODEL_LIMITATIONS,
    MODEL_STATUS_RETIRED,
    SUPPORTED_ML_METRICS,
)
from .dataset import prepare_metric_dataset
from .persistence import list_model_version_history, list_user_model_statuses
from .prediction import predict_metric_trend, validate_horizon_days


def get_user_ml_overview(
    user: AbstractBaseUser,
    *,
    dataframe: pd.DataFrame | None = None,
    selected_metric: str | None = None,
    selected_algorithm: str | None = None,
    horizon_days: int = DEFAULT_PREDICTION_HORIZON_DAYS,
) -> dict[str, Any]:
    """Build owner-scoped ML status, lifecycle history, evaluations, forecasts, and outliers."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to view ML analytics.')

    horizon = validate_horizon_days(horizon_days)

    prepared_datasets = {
        metric_key: prepare_metric_dataset(user, metric_key, dataframe=dataframe)
        for metric_key in SUPPORTED_ML_METRICS
    }
    dataset_stats = {
        metric_key: {
            'observation_count': ds.observation_count,
            'end_recorded_at': ds.end_recorded_at,
        }
        for metric_key, ds in prepared_datasets.items()
    }
    registry_statuses = list_user_model_statuses(user, dataset_stats=dataset_stats)

    metrics_summary: list[dict[str, Any]] = []
    prediction_charts: list[dict[str, Any]] = []
    comparison_charts: list[dict[str, Any]] = []
    anomaly_highlights: list[dict[str, Any]] = []
    lifecycle_records: list[dict[str, Any]] = []

    trained_regression_count = 0
    trained_anomaly_count = 0
    eligible_metric_count = 0
    stale_model_count = 0
    failed_training_count = 0
    total_anomaly_count = 0
    model_version_count = 0

    for metric_key, spec in SUPPORTED_ML_METRICS.items():
        dataset = prepared_datasets[metric_key]
        model_info = registry_statuses.get(metric_key, {})
        lr_info = model_info.get(ALGORITHM_LINEAR_REGRESSION, {})
        rf_info = model_info.get(ALGORITHM_RANDOM_FOREST, {})
        iso_info = model_info.get(ALGORITHM_ISOLATION_FOREST, {})

        has_trained_regression = bool(
            (lr_info.get('trained') and lr_info.get('lifecycle_status') == 'active')
            or (rf_info.get('trained') and rf_info.get('lifecycle_status') == 'active')
        )
        if has_trained_regression:
            trained_regression_count += 1
        if iso_info.get('trained') and iso_info.get('lifecycle_status') == 'active':
            trained_anomaly_count += 1
        if dataset.sufficiency[ALGORITHM_LINEAR_REGRESSION]['sufficient']:
            eligible_metric_count += 1

        for algo in ALL_ALGORITHMS:
            info = model_info.get(algo, {})
            if info.get('freshness') and info['freshness'].get('is_stale'):
                stale_model_count += 1
            failed_training_count += int(info.get('failed_attempt_count') or 0)
            model_version_count += int(info.get('version_count') or 0)
            if info.get('version_count') or info.get('failed_attempt_count'):
                lifecycle_records.append(
                    list_model_version_history(user, metric_key, algo)
                )

        anomaly_result = detect_metric_anomalies(
            user,
            metric_key,
            dataframe=dataframe,
            fit_if_missing=True,
        )
        total_anomaly_count += int(anomaly_result.get('anomaly_count', 0))
        if anomaly_result.get('anomaly_count', 0) > 0:
            anomaly_highlights.append(
                {
                    'metric_key': metric_key,
                    'metric_label': spec.label,
                    'unit': spec.unit,
                    'anomaly_count': anomaly_result['anomaly_count'],
                    'model_version': anomaly_result.get('model_version'),
                    'observations': anomaly_result['observations'],
                }
            )

        prediction_result = None
        prediction_chart = None
        actual_vs_predicted_chart = None
        has_any_regression_state = (
            has_trained_regression
            or lr_info.get('lifecycle_status') in {'incompatible', 'corrupted', MODEL_STATUS_RETIRED}
            or rf_info.get('lifecycle_status') in {'incompatible', 'corrupted', MODEL_STATUS_RETIRED}
        )
        if has_any_regression_state:
            algo_for_metric = (
                selected_algorithm
                if selected_metric == metric_key and selected_algorithm
                else None
            )
            prediction_result = predict_metric_trend(
                user,
                metric_key,
                algorithm=algo_for_metric,
                horizon_days=horizon,
                dataframe=dataframe,
            )
            if prediction_result.get('predicted'):
                chart_payload = build_ml_prediction_chart(
                    prediction_result,
                    anomaly_result=anomaly_result,
                )
                prediction_chart = {
                    'metric_key': metric_key,
                    'metric_label': spec.label,
                    'unit': spec.unit,
                    'chart_id': f'ml-prediction-chart-{spec.slug}',
                    'data_id': f'ml-prediction-chart-data-{spec.slug}',
                    'payload': {
                        'data': chart_payload['figure']['data'],
                        'layout': chart_payload['figure']['layout'],
                        'config': chart_payload['config'],
                    },
                    'prediction': prediction_result,
                }
                prediction_charts.append(prediction_chart)

                avp_payload = build_actual_vs_predicted_chart(prediction_result)
                if avp_payload is not None:
                    actual_vs_predicted_chart = {
                        'metric_key': metric_key,
                        'metric_label': spec.label,
                        'unit': spec.unit,
                        'chart_id': f'ml-avp-chart-{spec.slug}',
                        'data_id': f'ml-avp-chart-data-{spec.slug}',
                        'payload': {
                            'data': avp_payload['figure']['data'],
                            'layout': avp_payload['figure']['layout'],
                            'config': avp_payload['config'],
                        },
                        'prediction': prediction_result,
                    }
                    comparison_charts.append(actual_vs_predicted_chart)

        active_eval = None
        active_algo_label = None
        active_version = None
        active_freshness = None
        active_compatibility = None
        active_lifecycle_status = 'untrained'

        rf_active = rf_info.get('trained') and rf_info.get('lifecycle_status') == 'active'
        lr_active = lr_info.get('trained') and lr_info.get('lifecycle_status') == 'active'
        if rf_active and (
            not lr_active
            or (
                (rf_info.get('evaluation') or {}).get('mae', float('inf'))
                <= (lr_info.get('evaluation') or {}).get('mae', float('inf'))
            )
        ):
            active_info = rf_info
        elif lr_active:
            active_info = lr_info
        elif rf_info.get('lifecycle_status') in {'incompatible', 'corrupted'}:
            active_info = rf_info
        elif lr_info.get('lifecycle_status') in {'incompatible', 'corrupted'}:
            active_info = lr_info
        elif rf_info.get('lifecycle_status') == MODEL_STATUS_RETIRED or lr_info.get('lifecycle_status') == MODEL_STATUS_RETIRED:
            active_info = {'lifecycle_status': MODEL_STATUS_RETIRED}
        else:
            active_info = None

        if active_info is not None:
            active_eval = active_info.get('evaluation')
            active_algo_label = active_info.get('algorithm_label')
            active_version = active_info.get('version_id')
            active_freshness = active_info.get('freshness')
            active_compatibility = active_info.get('compatibility')
            active_lifecycle_status = active_info.get('lifecycle_status', 'untrained')

        if prediction_result is not None and not prediction_result.get('predicted'):
            unavailable_reason = prediction_result.get('message')
        elif not dataset.sufficiency[ALGORITHM_LINEAR_REGRESSION]['sufficient']:
            unavailable_reason = dataset.sufficiency[ALGORITHM_LINEAR_REGRESSION]['reason']
        elif not has_trained_regression:
            if active_lifecycle_status == MODEL_STATUS_RETIRED:
                unavailable_reason = 'Previously active model was retired. Retrain or roll back to a verified version.'
            else:
                unavailable_reason = f'No model has been trained for {spec.label} yet. Use Train / refresh models above.'
        else:
            unavailable_reason = None

        metrics_summary.append(
            {
                'key': metric_key,
                'slug': spec.slug,
                'label': spec.label,
                'unit': spec.unit,
                'raw_record_count': dataset.raw_record_count,
                'invalid_dropped_count': dataset.invalid_dropped_count,
                'duplicate_timestamp_count': dataset.duplicate_timestamp_count,
                'observation_count': dataset.observation_count,
                'start_recorded_at': dataset.start_recorded_at,
                'end_recorded_at': dataset.end_recorded_at,
                'sufficiency': dataset.sufficiency,
                'models': model_info,
                'has_trained_regression': has_trained_regression,
                'active_algorithm_label': active_algo_label,
                'active_version': active_version,
                'active_evaluation': active_eval,
                'active_freshness': active_freshness,
                'active_compatibility': active_compatibility,
                'active_lifecycle_status': active_lifecycle_status,
                'unavailable_reason': unavailable_reason,
                'anomaly': anomaly_result,
                'prediction': prediction_result,
                'prediction_chart': prediction_chart,
                'actual_vs_predicted_chart': actual_vs_predicted_chart,
            }
        )

    selected_metric_entry = None
    if selected_metric:
        selected_metric_entry = next(
            (item for item in metrics_summary if item['key'] == selected_metric),
            None,
        )
    if selected_metric_entry is None and metrics_summary:
        selected_metric_entry = next(
            (item for item in metrics_summary if item['has_trained_regression']),
            metrics_summary[0],
        )

    return {
        'metrics': metrics_summary,
        'selected_metric': selected_metric_entry,
        'horizon_days': horizon,
        'eligible_metric_count': eligible_metric_count,
        'trained_regression_count': trained_regression_count,
        'trained_anomaly_count': trained_anomaly_count,
        'stale_model_count': stale_model_count,
        'failed_training_count': failed_training_count,
        'total_anomaly_count': total_anomaly_count,
        'model_version_count': model_version_count,
        'prediction_charts': prediction_charts,
        'comparison_charts': comparison_charts,
        'lifecycle_records': lifecycle_records,
        'anomaly_highlights': anomaly_highlights,
        'thresholds': {
            'linear_regression': MIN_OBSERVATIONS_LINEAR,
            'random_forest': MIN_OBSERVATIONS_RANDOM_FOREST,
            'isolation_forest': MIN_OBSERVATIONS_ANOMALY,
        },
        'prediction_disclaimer': EXPERIMENTAL_PREDICTION_DISCLAIMER,
        'interval_disclaimer': INTERVAL_DISCLAIMER,
        'anomaly_disclaimer': ANOMALY_DETECTION_DISCLAIMER,
        'limitations': list(MODEL_LIMITATIONS),
    }
