from decimal import Decimal

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models


class HealthProfile(models.Model):
    GENDER_CHOICES = [
        ('female', 'Female'),
        ('male', 'Male'),
        ('non_binary', 'Non-binary'),
        ('prefer_not_to_say', 'Prefer not to say'),
        ('other', 'Other'),
    ]
    BLOOD_GROUP_CHOICES = [
        ('a_positive', 'A+'),
        ('a_negative', 'A-'),
        ('b_positive', 'B+'),
        ('b_negative', 'B-'),
        ('ab_positive', 'AB+'),
        ('ab_negative', 'AB-'),
        ('o_positive', 'O+'),
        ('o_negative', 'O-'),
        ('unknown', 'Unknown'),
    ]

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='health_profile',
    )
    date_of_birth = models.DateField(blank=True, null=True)
    gender = models.CharField(
        max_length=32,
        choices=GENDER_CHOICES,
        blank=True,
    )
    height_cm = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        blank=True,
        null=True,
        validators=[
            MinValueValidator(Decimal('30')),
            MaxValueValidator(Decimal('300')),
        ],
    )
    weight_kg = models.DecimalField(
        max_digits=5,
        decimal_places=2,
        blank=True,
        null=True,
        validators=[
            MinValueValidator(Decimal('2')),
            MaxValueValidator(Decimal('500')),
        ],
    )
    blood_group = models.CharField(
        max_length=32,
        choices=BLOOD_GROUP_CHOICES,
        blank=True,
    )
    allergies = models.TextField(blank=True)
    medical_conditions = models.TextField(blank=True)
    medications = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at']

    def __str__(self):
        return f'Health profile for {self.user_id}'

    @property
    def bmi(self):
        if not self.height_cm or not self.weight_kg:
            return None
        height_m = self.height_cm / Decimal('100')
        if height_m <= 0:
            return None
        return round(self.weight_kg / (height_m * height_m), 1)

    @property
    def is_complete(self):
        return all([
            self.date_of_birth,
            self.gender,
            self.height_cm,
            self.weight_kg,
            self.blood_group,
        ])
