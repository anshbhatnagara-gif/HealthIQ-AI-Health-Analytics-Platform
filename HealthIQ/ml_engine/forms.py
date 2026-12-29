import re

from django import forms

from .services.constants import (
    ALGORITHM_ISOLATION_FOREST,
    ALGORITHM_LABELS,
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    DEFAULT_PREDICTION_HORIZON_DAYS,
    MAX_PREDICTION_HORIZON_DAYS,
    MIN_PREDICTION_HORIZON_DAYS,
    SUPPORTED_ML_METRICS,
)

_VERSION_ID_RE = re.compile(r'^[A-Za-z0-9_-]{8,64}$')

_METRIC_CHOICES = tuple(
    (key, f'{spec.label} ({spec.unit})')
    for key, spec in SUPPORTED_ML_METRICS.items()
)

_TRAIN_METRIC_CHOICES = (('all', 'All eligible metrics'),) + _METRIC_CHOICES

_ALL_ALGORITHM_CHOICES = (
    (ALGORITHM_LINEAR_REGRESSION, ALGORITHM_LABELS[ALGORITHM_LINEAR_REGRESSION]),
    (ALGORITHM_RANDOM_FOREST, ALGORITHM_LABELS[ALGORITHM_RANDOM_FOREST]),
    (ALGORITHM_ISOLATION_FOREST, ALGORITHM_LABELS[ALGORITHM_ISOLATION_FOREST]),
)

_TRAIN_ALGORITHM_CHOICES = (
    ('all', 'All eligible algorithms'),
) + _ALL_ALGORITHM_CHOICES

_PREDICT_ALGORITHM_CHOICES = (
    ('', 'Auto-select best trained model'),
    (ALGORITHM_LINEAR_REGRESSION, ALGORITHM_LABELS[ALGORITHM_LINEAR_REGRESSION]),
    (ALGORITHM_RANDOM_FOREST, ALGORITHM_LABELS[ALGORITHM_RANDOM_FOREST]),
)


class MLTrainForm(forms.Form):
    metric_key = forms.ChoiceField(
        choices=_TRAIN_METRIC_CHOICES,
        initial='all',
        label='Metric to train',
    )
    algorithm = forms.ChoiceField(
        choices=_TRAIN_ALGORITHM_CHOICES,
        initial='all',
        label='Algorithm',
    )


class MLPredictQueryForm(forms.Form):
    metric_key = forms.ChoiceField(
        required=False,
        choices=(('', 'Select a metric'),) + _METRIC_CHOICES,
        label='Health metric',
    )
    algorithm = forms.ChoiceField(
        required=False,
        choices=_PREDICT_ALGORITHM_CHOICES,
        label='Model algorithm',
    )
    horizon_days = forms.IntegerField(
        required=False,
        min_value=MIN_PREDICTION_HORIZON_DAYS,
        max_value=MAX_PREDICTION_HORIZON_DAYS,
        initial=DEFAULT_PREDICTION_HORIZON_DAYS,
        label='Forecast horizon (days)',
    )

    def clean_horizon_days(self):
        value = self.cleaned_data.get('horizon_days')
        if value is None:
            return DEFAULT_PREDICTION_HORIZON_DAYS
        return value


class MLApiPredictForm(forms.Form):
    metric_key = forms.ChoiceField(
        required=True,
        choices=_METRIC_CHOICES,
        label='Health metric',
    )
    algorithm = forms.ChoiceField(
        required=False,
        choices=_PREDICT_ALGORITHM_CHOICES,
        label='Model algorithm',
    )
    horizon_days = forms.IntegerField(
        required=False,
        min_value=MIN_PREDICTION_HORIZON_DAYS,
        max_value=MAX_PREDICTION_HORIZON_DAYS,
        initial=DEFAULT_PREDICTION_HORIZON_DAYS,
        label='Forecast horizon (days)',
    )

    def clean_horizon_days(self):
        value = self.cleaned_data.get('horizon_days')
        if value is None:
            return DEFAULT_PREDICTION_HORIZON_DAYS
        return value


class MLAnomalyQueryForm(forms.Form):
    metric_key = forms.ChoiceField(
        required=True,
        choices=_METRIC_CHOICES,
        label='Health metric',
    )


class MLVersionQueryForm(forms.Form):
    metric_key = forms.ChoiceField(
        required=True,
        choices=_METRIC_CHOICES,
        label='Health metric',
    )
    algorithm = forms.ChoiceField(
        required=True,
        choices=_ALL_ALGORITHM_CHOICES,
        label='Algorithm',
    )


class MLRollbackForm(forms.Form):
    metric_key = forms.ChoiceField(
        required=True,
        choices=_METRIC_CHOICES,
    )
    algorithm = forms.ChoiceField(
        required=True,
        choices=_ALL_ALGORITHM_CHOICES,
    )
    version_id = forms.CharField(
        required=True,
        min_length=8,
        max_length=64,
    )

    def clean_version_id(self):
        value = self.cleaned_data['version_id'].strip()
        if not _VERSION_ID_RE.fullmatch(value):
            raise forms.ValidationError('Invalid model version identifier.')
        return value


class MLRetireForm(forms.Form):
    metric_key = forms.ChoiceField(
        required=True,
        choices=_METRIC_CHOICES,
    )
    algorithm = forms.ChoiceField(
        required=True,
        choices=_ALL_ALGORITHM_CHOICES,
    )
    version_id = forms.CharField(
        required=True,
        min_length=8,
        max_length=64,
    )
    reason = forms.CharField(
        required=False,
        max_length=200,
    )

    def clean_version_id(self):
        value = self.cleaned_data['version_id'].strip()
        if not _VERSION_ID_RE.fullmatch(value):
            raise forms.ValidationError('Invalid model version identifier.')
        return value
