from django import forms

from .models import HealthRecord


UNIT_CHOICES_BY_TYPE = {
    HealthRecord.RecordType.BLOOD_PRESSURE: [
        (HealthRecord.Unit.MMHG, HealthRecord.Unit.MMHG),
    ],
    HealthRecord.RecordType.HEART_RATE: [
        (HealthRecord.Unit.BPM, HealthRecord.Unit.BPM),
    ],
    HealthRecord.RecordType.BLOOD_GLUCOSE: [
        (HealthRecord.Unit.MG_DL, HealthRecord.Unit.MG_DL),
    ],
    HealthRecord.RecordType.BODY_TEMPERATURE: [
        (HealthRecord.Unit.CELSIUS, HealthRecord.Unit.CELSIUS),
        (HealthRecord.Unit.FAHRENHEIT, HealthRecord.Unit.FAHRENHEIT),
    ],
}


class HealthRecordForm(forms.ModelForm):
    unit = forms.ChoiceField(choices=HealthRecord.Unit.choices)

    class Meta:
        model = HealthRecord
        fields = [
            'record_type',
            'recorded_at',
            'systolic',
            'diastolic',
            'measurement_value',
            'unit',
            'notes',
        ]
        widgets = {
            'record_type': forms.Select(),
            'recorded_at': forms.DateTimeInput(
                format='%Y-%m-%dT%H:%M',
                attrs={'type': 'datetime-local'},
            ),
            'systolic': forms.NumberInput(attrs={'min': '1', 'max': '500', 'step': '1'}),
            'diastolic': forms.NumberInput(attrs={'min': '1', 'max': '400', 'step': '1'}),
            'measurement_value': forms.NumberInput(
                attrs={'min': '0.01', 'step': '0.01'}
            ),
            'notes': forms.Textarea(
                attrs={'rows': 4, 'placeholder': 'Optional notes about this measurement'}
            ),
        }
        labels = {
            'record_type': 'Measurement type',
            'recorded_at': 'Date and time measured',
            'systolic': 'Systolic pressure (mmHg)',
            'diastolic': 'Diastolic pressure (mmHg)',
            'measurement_value': 'Measurement value',
            'notes': 'Notes (optional)',
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        record_type = (
            self.data.get(self.add_prefix('record_type'))
            if self.is_bound
            else self.instance.record_type
        )
        self.fields['unit'].choices = UNIT_CHOICES_BY_TYPE.get(
            record_type,
            HealthRecord.Unit.choices,
        )
        if not self.is_bound and record_type:
            choices = self.fields['unit'].choices
            if choices:
                self.initial.setdefault('unit', choices[0][0])
