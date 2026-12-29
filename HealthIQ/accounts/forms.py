from django import forms
from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from PIL import Image
from io import BytesIO

from allauth.account.forms import SignupForm


class HealthIQSignupForm(SignupForm):
    full_name = forms.CharField(
        max_length=255,
        label='Full name',
        widget=forms.TextInput(
            attrs={
                'autocomplete': 'name',
                'placeholder': 'Enter your full name',
            }
        ),
    )
    accept_terms = forms.BooleanField(
        label='I agree to the Terms of Use',
    )
    accept_privacy = forms.BooleanField(
        label='I agree to the Privacy Policy',
    )

    def clean_email(self):
        email = self.cleaned_data['email'].strip().lower()
        if get_user_model().objects.filter(email__iexact=email).exists():
            raise forms.ValidationError('An account with this email already exists.')
        return email

    def custom_signup(self, request, user):
        from django.utils import timezone

        user.full_name = self.cleaned_data['full_name'].strip()
        user.terms_accepted_at = timezone.now()
        user.privacy_accepted_at = timezone.now()
        user.save(
            update_fields=[
                'full_name',
                'terms_accepted_at',
                'privacy_accepted_at',
            ]
        )


class ProfileEditForm(forms.ModelForm):
    full_name = forms.CharField(
        max_length=255,
        label='Full name',
        strip=True,
        widget=forms.TextInput(
            attrs={
                'autocomplete': 'name',
                'placeholder': 'Enter your full name',
            }
        ),
    )

    class Meta:
        model = get_user_model()
        fields = ['full_name', 'profile_photo']

    def clean_full_name(self):
        full_name = self.cleaned_data['full_name'].strip()
        if not full_name:
            raise ValidationError('Full name is required.')
        return full_name

    def clean_profile_photo(self):
        photo = self.cleaned_data.get('profile_photo')
        if not photo:
            return photo

        if photo.size > 5 * 1024 * 1024:
            raise ValidationError('Profile photos must be 5 MB or smaller.')

        if photo.content_type not in {'image/jpeg', 'image/png', 'image/webp'}:
            raise ValidationError('Upload a JPEG, PNG, or WebP image.')

        try:
            photo.seek(0)
            image = Image.open(BytesIO(photo.read()))
            image.verify()
            photo.seek(0)
            image = Image.open(photo)
            image_format = image.format
            width, height = image.size
        except Exception as error:
            raise ValidationError('The uploaded file is not a valid image.') from error

        if image_format not in {'JPEG', 'PNG', 'WEBP'}:
            raise ValidationError('Upload a JPEG, PNG, or WebP image.')
        if width > 4000 or height > 4000:
            raise ValidationError('Profile photo dimensions must not exceed 4000 x 4000 pixels.')

        photo.seek(0)
        return photo


class AccountDeletionForm(forms.Form):
    confirmation = forms.CharField(
        max_length=16,
        label='Type DELETE to confirm',
        widget=forms.TextInput(
            attrs={
                'autocomplete': 'off',
                'required': True,
            }
        ),
    )

    def clean_confirmation(self):
        confirmation = self.cleaned_data['confirmation'].strip()
        if confirmation != 'DELETE':
            raise forms.ValidationError('Enter DELETE exactly to confirm.')
        return confirmation
