from django import forms
from django.core.exceptions import ValidationError


class AnalyticsDateRangeForm(forms.Form):
    period = forms.ChoiceField(
        required=False,
        choices=(('week', 'Weekly'), ('month', 'Monthly')),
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

    def clean(self):
        cleaned_data = super().clean()
        start_date = cleaned_data.get('start_date')
        end_date = cleaned_data.get('end_date')
        if start_date and end_date and start_date > end_date:
            raise ValidationError('The start date must be on or before the end date.')
        return cleaned_data
