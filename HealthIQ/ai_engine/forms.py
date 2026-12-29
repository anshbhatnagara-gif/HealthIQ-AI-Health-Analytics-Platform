from django import forms

from .models import HealthInsightRecord


class InsightFilterForm(forms.Form):
    metric_key = forms.CharField(
        required=False,
        max_length=120,
        label='Metric',
    )
    category = forms.ChoiceField(
        required=False,
        choices=(('', 'All categories'),) + tuple(HealthInsightRecord.Category.choices),
        label='Category',
    )
    status = forms.ChoiceField(
        required=False,
        choices=(('', 'All statuses'),) + tuple(HealthInsightRecord.Status.choices),
        label='Status',
    )

    def clean_metric_key(self):
        return (self.cleaned_data.get('metric_key') or '').strip()


class InsightActionForm(forms.Form):
    ACTION_CHOICES = (
        ('review', 'Mark reviewed'),
        ('dismiss', 'Dismiss'),
        ('reopen', 'Reopen'),
    )
    action = forms.ChoiceField(choices=ACTION_CHOICES, required=True)
