import logging

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from analytics_engine.services.records import get_user_records_dataframe

from .forms import (
    MLAnomalyQueryForm,
    MLApiPredictForm,
    MLPredictQueryForm,
    MLRetireForm,
    MLRollbackForm,
    MLTrainForm,
    MLVersionQueryForm,
)
from .services import (
    ALGORITHM_ISOLATION_FOREST,
    DEFAULT_PREDICTION_HORIZON_DAYS,
    ModelLifecycleError,
    UnsafeModelArtifactError,
    detect_metric_anomalies,
    get_user_ml_overview,
    list_model_version_history,
    predict_metric_trend,
    retire_model_version,
    rollback_model_version,
    train_all_eligible_models,
    train_anomaly_model,
    train_regression_model,
)
from .services.constants import REGRESSION_ALGORITHMS, SUPPORTED_ML_METRICS
from .storage import UnsafeModelStoragePath, owner_storage_directory

logger = logging.getLogger('HealthIQ.ml_engine')


def _private_no_store(response):
    response['Cache-Control'] = (
        'private, no-store, no-cache, max-age=0, must-revalidate'
    )
    response['Pragma'] = 'no-cache'
    response['Expires'] = '0'
    response['X-Content-Type-Options'] = 'nosniff'
    return response


def _render_dashboard(
    request,
    *,
    predict_form=None,
    train_form=None,
    selected_metric=None,
    selected_algorithm=None,
    horizon_days=DEFAULT_PREDICTION_HORIZON_DAYS,
    status_code=200,
):
    shared_dataframe = get_user_records_dataframe(request.user)
    overview = get_user_ml_overview(
        request.user,
        dataframe=shared_dataframe,
        selected_metric=selected_metric,
        selected_algorithm=selected_algorithm,
        horizon_days=horizon_days,
    )
    response = render(
        request,
        'ml_engine/dashboard.html',
        {
            'ml_overview': overview,
            'predict_form': predict_form if predict_form is not None else MLPredictQueryForm(),
            'train_form': train_form if train_form is not None else MLTrainForm(),
            'selected_metric_key': selected_metric,
            'selected_algorithm': selected_algorithm or '',
            'horizon_days': horizon_days,
        },
        status=status_code,
    )
    return _private_no_store(response)


@login_required
@require_GET
def ml_dashboard(request):
    query_form = MLPredictQueryForm(request.GET or None)
    status_code = 200

    if request.GET and not query_form.is_valid():
        status_code = 400
        selected_metric = None
        selected_algorithm = None
        horizon_days = DEFAULT_PREDICTION_HORIZON_DAYS
    elif request.GET:
        selected_metric = query_form.cleaned_data.get('metric_key') or None
        selected_algorithm = query_form.cleaned_data.get('algorithm') or None
        horizon_days = query_form.cleaned_data.get('horizon_days') or DEFAULT_PREDICTION_HORIZON_DAYS
    else:
        selected_metric = None
        selected_algorithm = None
        horizon_days = DEFAULT_PREDICTION_HORIZON_DAYS

    return _render_dashboard(
        request,
        predict_form=query_form,
        selected_metric=selected_metric,
        selected_algorithm=selected_algorithm,
        horizon_days=horizon_days,
        status_code=status_code,
    )


@login_required
@require_POST
def ml_train(request):
    form = MLTrainForm(request.POST)
    if not form.is_valid():
        return _render_dashboard(request, train_form=form, status_code=400)

    metric_key = form.cleaned_data['metric_key']
    algorithm = form.cleaned_data['algorithm']
    shared_dataframe = get_user_records_dataframe(request.user)
    owner_hash = owner_storage_directory(request.user.pk)[:12]

    if metric_key == 'all' and algorithm == 'all':
        summary = train_all_eligible_models(request.user, dataframe=shared_dataframe)
        logger.info(
            'ML batch training completed owner=%s trained=%s skipped=%s failed=%s in_progress=%s',
            owner_hash,
            summary['trained_count'],
            summary['skipped_count'],
            summary.get('failed_count', 0),
            summary.get('in_progress_count', 0),
        )
        if summary['trained_count'] > 0:
            note = (
                f"Trained {summary['trained_count']} experimental model(s); "
                f"{summary['skipped_count']} skipped due to minimum data requirements."
            )
            if summary.get('failed_count'):
                note += f" {summary['failed_count']} failed safely (previous verified models kept)."
            if summary.get('in_progress_count'):
                note += f" {summary['in_progress_count']} skipped because training is already running."
            messages.success(request, note)
        elif summary.get('in_progress_count'):
            messages.info(request, 'A training job is already running for one or more models.')
        elif summary.get('failed_count'):
            messages.warning(
                request,
                'Training failed safely without replacing any previously verified models.',
            )
        else:
            messages.info(
                request,
                'No models were trained because no metric meets the minimum historical observation count yet.',
            )
        return redirect('ml_engine:dashboard')

    if metric_key == 'all':
        trained = 0
        skipped = 0
        failed = 0
        in_progress = 0

        for m_key in SUPPORTED_ML_METRICS:
            if algorithm == ALGORITHM_ISOLATION_FOREST:
                outcome = train_anomaly_model(request.user, m_key, dataframe=shared_dataframe)
            else:
                outcome = train_regression_model(
                    request.user,
                    m_key,
                    algorithm=algorithm,
                    dataframe=shared_dataframe,
                )
            if outcome['trained']:
                trained += 1
            elif outcome['status'] == 'training_in_progress':
                in_progress += 1
            elif outcome['status'] == 'training_failed':
                failed += 1
            else:
                skipped += 1
        logger.info(
            'ML algorithm training completed owner=%s algo=%s trained=%s skipped=%s failed=%s in_progress=%s',
            owner_hash,
            algorithm,
            trained,
            skipped,
            failed,
            in_progress,
        )
        msg = f'Completed training for {trained} metric(s); {skipped} skipped due to data requirements.'
        if failed:
            msg += f' {failed} failed safely.'
        if in_progress:
            msg += f' {in_progress} already in progress.'
        messages.info(request, msg)
        return redirect('ml_engine:dashboard')

    if algorithm == 'all':
        outcomes = [
            train_regression_model(
                request.user,
                metric_key,
                algorithm=reg_algo,
                dataframe=shared_dataframe,
            )
            for reg_algo in REGRESSION_ALGORITHMS
        ]
        outcomes.append(
            train_anomaly_model(request.user, metric_key, dataframe=shared_dataframe)
        )
        trained = sum(1 for item in outcomes if item['trained'])
        failed = sum(1 for item in outcomes if item['status'] == 'training_failed')
        in_progress = sum(1 for item in outcomes if item['status'] == 'training_in_progress')
        skipped = len(outcomes) - trained - failed - in_progress
        logger.info(
            'ML metric training completed owner=%s metric=%s trained=%s skipped=%s failed=%s in_progress=%s',
            owner_hash,
            metric_key,
            trained,
            skipped,
            failed,
            in_progress,
        )
        if trained > 0:
            msg = f'Trained {trained} model(s) for {metric_key}; {skipped} skipped due to data requirements.'
            if failed:
                msg += f' {failed} failed safely.'
            if in_progress:
                msg += f' {in_progress} already in progress.'
            messages.success(request, msg)
        else:
            messages.warning(request, outcomes[0]['message'])
        return redirect(f"{reverse('ml_engine:dashboard')}?metric_key={metric_key}")

    if algorithm == ALGORITHM_ISOLATION_FOREST:
        outcome = train_anomaly_model(request.user, metric_key, dataframe=shared_dataframe)
    else:
        outcome = train_regression_model(
            request.user,
            metric_key,
            algorithm=algorithm,
            dataframe=shared_dataframe,
        )

    logger.info(
        'ML single training completed owner=%s metric=%s algo=%s status=%s',
        owner_hash,
        metric_key,
        algorithm,
        outcome['status'],
    )
    if outcome['trained']:
        messages.success(request, outcome['message'])
    elif outcome['status'] == 'training_in_progress':
        messages.info(request, outcome['message'])
    else:
        messages.warning(request, outcome['message'])
    return redirect(f"{reverse('ml_engine:dashboard')}?metric_key={metric_key}")


@login_required
@require_POST
def ml_rollback(request):
    form = MLRollbackForm(request.POST)
    if not form.is_valid():
        return _render_dashboard(request, status_code=400)

    metric_key = form.cleaned_data['metric_key']
    algorithm = form.cleaned_data['algorithm']
    version_id = form.cleaned_data['version_id']
    owner_hash = owner_storage_directory(request.user.pk)[:12]

    try:
        result = rollback_model_version(
            request.user,
            metric_key=metric_key,
            algorithm=algorithm,
            target_version_id=version_id,
        )
        logger.info(
            'ML model rollback owner=%s metric=%s algo=%s status=%s',
            owner_hash,
            metric_key,
            algorithm,
            result['status'],
        )
        if result['status'] == 'rolled_back':
            messages.success(request, result['message'])
        else:
            messages.info(request, result['message'])
    except (ModelLifecycleError, UnsafeModelArtifactError, UnsafeModelStoragePath) as error:
        logger.warning(
            'ML model rollback rejected owner=%s metric=%s algo=%s',
            owner_hash,
            metric_key,
            algorithm,
        )
        messages.warning(request, str(error))

    return redirect(f"{reverse('ml_engine:dashboard')}?metric_key={metric_key}")


@login_required
@require_POST
def ml_retire(request):
    form = MLRetireForm(request.POST)
    if not form.is_valid():
        return _render_dashboard(request, status_code=400)

    metric_key = form.cleaned_data['metric_key']
    algorithm = form.cleaned_data['algorithm']
    version_id = form.cleaned_data['version_id']
    reason = form.cleaned_data.get('reason') or 'Retired by owner.'
    owner_hash = owner_storage_directory(request.user.pk)[:12]

    try:
        result = retire_model_version(
            request.user,
            metric_key=metric_key,
            algorithm=algorithm,
            target_version_id=version_id,
            reason=reason,
        )
        logger.info(
            'ML model retirement owner=%s metric=%s algo=%s status=%s',
            owner_hash,
            metric_key,
            algorithm,
            result['status'],
        )
        if result['status'] == 'retired':
            messages.success(request, result['message'])
        else:
            messages.info(request, result['message'])
    except (ModelLifecycleError, UnsafeModelArtifactError, UnsafeModelStoragePath) as error:
        logger.warning(
            'ML model retirement rejected owner=%s metric=%s algo=%s',
            owner_hash,
            metric_key,
            algorithm,
        )
        messages.warning(request, str(error))

    return redirect(f"{reverse('ml_engine:dashboard')}?metric_key={metric_key}")


@login_required
@require_GET
def ml_versions_json(request):
    form = MLVersionQueryForm(request.GET)
    if not form.is_valid():
        return _private_no_store(
            JsonResponse(
                {
                    'status': 'invalid_request',
                    'errors': form.errors,
                },
                status=400,
            )
        )

    history = list_model_version_history(
        request.user,
        form.cleaned_data['metric_key'],
        form.cleaned_data['algorithm'],
    )
    return _private_no_store(JsonResponse({'status': 'ok', **history}, status=200))


@login_required
@require_GET
def ml_predict_json(request):
    form = MLApiPredictForm(request.GET)
    if not form.is_valid():
        return _private_no_store(
            JsonResponse(
                {
                    'status': 'invalid_request',
                    'predicted': False,
                    'errors': form.errors,
                },
                status=400,
            )
        )

    metric_key = form.cleaned_data['metric_key']
    algorithm = form.cleaned_data.get('algorithm') or None
    horizon_days = form.cleaned_data['horizon_days']

    result = predict_metric_trend(
        request.user,
        metric_key,
        algorithm=algorithm,
        horizon_days=horizon_days,
    )
    return _private_no_store(JsonResponse(result, status=200))


@login_required
@require_GET
def ml_anomalies_json(request):
    form = MLAnomalyQueryForm(request.GET)
    if not form.is_valid():
        return _private_no_store(
            JsonResponse(
                {
                    'status': 'invalid_request',
                    'available': False,
                    'errors': form.errors,
                },
                status=400,
            )
        )

    metric_key = form.cleaned_data['metric_key']
    result = detect_metric_anomalies(request.user, metric_key, fit_if_missing=True)
    return _private_no_store(JsonResponse(result, status=200))
