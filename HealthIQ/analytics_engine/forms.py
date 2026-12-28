from django import forms
from django.core.exceptions import ValidationError

from .services.multi_metric import METRIC_SERIES_SPECS

MAX_COMPARE_METRICS = 6

_METRIC_CHOICES = tuple(
    (key, f"{spec['label']} ({spec['unit']})")
    for key, spec in METRIC_SERIES_SPECS.items()
)

_MODE_CHOICES = (
    ('dual_axis', 'Dual axis (up to 2 units)'),
    ('raw', 'Raw values'),
    ('normalized', 'Normalized (z-score)'),
)


class AnalyticsDateRangeForm(forms.Form):
    period = forms.ChoiceField(
        required=False,
        choices=(('week', 'Weekly'), ('month', 'Monthly'), ('year', 'Yearly')),
        initial='month',
        label='Trend interval',
    )
    start_date = forms.DateField(
        required=False,
        label='From',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    end_date = forms.DateField(
        required=False,
        label='Through',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    compare_a_start = forms.DateField(
        required=False,
        label='Period A from',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    compare_a_end = forms.DateField(
        required=False,
        label='Period A through',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    compare_b_start = forms.DateField(
        required=False,
        label='Period B from',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    compare_b_end = forms.DateField(
        required=False,
        label='Period B through',
        widget=forms.DateInput(attrs={'type': 'date'}),
    )
    compare_metrics = forms.MultipleChoiceField(
        required=False,
        choices=_METRIC_CHOICES,
        widget=forms.CheckboxSelectMultiple,
        label='Metrics to compare',
    )
    compare_mode = forms.ChoiceField(
        required=False,
        choices=_MODE_CHOICES,
        initial='dual_axis',
        label='Comparison mode',
    )

    def clean(self):
        cleaned_data = super().clean()
        start_date = cleaned_data.get('start_date')
        end_date = cleaned_data.get('end_date')
        if start_date and end_date and start_date > end_date:
            raise ValidationError('The start date must be on or before the end date.')

        a_start = cleaned_data.get('compare_a_start')
        a_end = cleaned_data.get('compare_a_end')
        b_start = cleaned_data.get('compare_b_start')
        b_end = cleaned_data.get('compare_b_end')

        a_partial = bool(a_start) ^ bool(a_end)
        b_partial = bool(b_start) ^ bool(b_end)
        a_complete = bool(a_start and a_end)
        b_complete = bool(b_start and b_end)

        if a_partial:
            raise ValidationError('Enter both start and end dates for Period A.')
        if b_partial:
            raise ValidationError('Enter both start and end dates for Period B.')
        if a_complete ^ b_complete:
            raise ValidationError(
                'Enter both Period A and Period B date ranges to compare periods.'
            )
        if a_complete and b_complete:
            if a_start > a_end:
                raise ValidationError(
                    'Period A start date must be on or before Period A end date.'
                )
            if b_start > b_end:
                raise ValidationError(
                    'Period B start date must be on or before Period B end date.'
                )
            if (a_start, a_end) == (b_start, b_end):
                raise ValidationError(
                    'Period A and Period B must cover different date ranges.'
                )

        selected_metrics = cleaned_data.get('compare_metrics') or []
        if len(selected_metrics) > MAX_COMPARE_METRICS:
            raise ValidationError(
                f'Select at most {MAX_COMPARE_METRICS} metric series to compare.'
            )
        compare_mode = cleaned_data.get('compare_mode') or 'dual_axis'
        cleaned_data['compare_mode'] = compare_mode
        if selected_metrics and compare_mode in ('dual_axis', 'raw'):
            distinct_units = {
                METRIC_SERIES_SPECS[key]['unit']
                for key in selected_metrics
                if key in METRIC_SERIES_SPECS
            }
            if len(distinct_units) > 2:
                raise ValidationError(
                    'Dual-axis mode supports at most two distinct units. '
                    'Select two units or switch to normalized (z-score) mode.'
                )

        return cleaned_data
