from datetime import date

from django import forms

from .models import HealthProfile


class HealthProfileForm(forms.ModelForm):
    class Meta:
        model = HealthProfile
        fields = [
            'date_of_birth',
            'gender',
            'height_cm',
            'weight_kg',
            'blood_group',
            'allergies',
            'medical_conditions',
            'medications',
        ]
        widgets = {
            'date_of_birth': forms.DateInput(
                attrs={'type': 'date', 'max': date.today().isoformat()}
            ),
            'gender': forms.Select(),
            'height_cm': forms.NumberInput(
                attrs={'min': '30', 'max': '300', 'step': '0.1'}
            ),
            'weight_kg': forms.NumberInput(
                attrs={'min': '2', 'max': '500', 'step': '0.1'}
            ),
            'blood_group': forms.Select(),
            'allergies': forms.Textarea(
                attrs={'rows': 3, 'placeholder': 'Known allergies, if any'}
            ),
            'medical_conditions': forms.Textarea(
                attrs={'rows': 3, 'placeholder': 'Relevant medical conditions, if any'}
            ),
            'medications': forms.Textarea(
                attrs={'rows': 3, 'placeholder': 'Current medications, if any'}
            ),
        }

    def clean_date_of_birth(self):
        dob = self.cleaned_data.get('date_of_birth')
        if dob:
            today = date.today()
            if dob >= today:
                raise forms.ValidationError('Date of birth must be before today.')
            age = today.year - dob.year - (
                (today.month, today.day) < (dob.month, dob.day)
            )
            if age > 120:
                raise forms.ValidationError('Enter a valid date of birth.')
        return dob
