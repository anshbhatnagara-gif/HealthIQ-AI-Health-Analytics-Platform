from django.conf import settings
from django.core.exceptions import ValidationError
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.db.models import F, Q
from django.utils import timezone


class HealthRecord(models.Model):
    class RecordType(models.TextChoices):
        BLOOD_PRESSURE = 'blood_pressure', 'Blood Pressure'
        HEART_RATE = 'heart_rate', 'Heart Rate'
        BLOOD_GLUCOSE = 'blood_glucose', 'Blood Glucose'
        BODY_TEMPERATURE = 'body_temperature', 'Body Temperature'

    class Unit(models.TextChoices):
        MMHG = 'mmHg', 'mmHg'
        BPM = 'BPM', 'BPM'
        MG_DL = 'mg/dL', 'mg/dL'
        CELSIUS = '°C', '°C'
        FAHRENHEIT = '°F', '°F'

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name='health_records',
    )
    record_type = models.CharField(max_length=32, choices=RecordType.choices)
    recorded_at = models.DateTimeField(default=timezone.now)
    systolic = models.PositiveSmallIntegerField(
        blank=True,
        null=True,
        validators=[MinValueValidator(1), MaxValueValidator(500)],
    )
    diastolic = models.PositiveSmallIntegerField(
        blank=True,
        null=True,
        validators=[MinValueValidator(1), MaxValueValidator(400)],
    )
    measurement_value = models.DecimalField(
        max_digits=9,
        decimal_places=2,
        blank=True,
        null=True,
        validators=[
            MinValueValidator(0),
            MaxValueValidator(100000),
        ],
    )
    unit = models.CharField(max_length=8, choices=Unit.choices)
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-recorded_at', '-created_at']
        indexes = [
            models.Index(
                fields=['user', 'recorded_at'],
                name='hr_user_recorded_idx',
            ),
            models.Index(
                fields=['user', 'record_type', 'recorded_at'],
                name='hr_user_type_date_idx',
            ),
        ]
        constraints = [
            models.CheckConstraint(
                condition=(
                    Q(
                        record_type='blood_pressure',
                        systolic__isnull=False,
                        diastolic__isnull=False,
                        measurement_value__isnull=True,
                        unit='mmHg',
                    )
                    | Q(
                        record_type='heart_rate',
                        systolic__isnull=True,
                        diastolic__isnull=True,
                        measurement_value__gt=0,
                        measurement_value__lte=1000,
                        unit='BPM',
                    )
                    | Q(
                        record_type='blood_glucose',
                        systolic__isnull=True,
                        diastolic__isnull=True,
                        measurement_value__gt=0,
                        measurement_value__lte=10000,
                        unit='mg/dL',
                    )
                    | Q(
                        record_type='body_temperature',
                        systolic__isnull=True,
                        diastolic__isnull=True,
                        measurement_value__isnull=False,
                        unit__in=['°C', '°F'],
                    )
                ),
                name='healthrec_valid_record_shape',
            ),
            models.CheckConstraint(
                condition=(
                    ~Q(record_type='blood_pressure')
                    | (
                        Q(systolic__gt=F('diastolic'))
                        & Q(systolic__lte=500)
                        & Q(diastolic__lte=400)
                    )
                ),
                name='healthrec_valid_bp_values',
            ),
            models.CheckConstraint(
                condition=(
                    ~Q(record_type='body_temperature')
                    | (
                        Q(unit='°C', measurement_value__gte=-100, measurement_value__lte=100)
                        | Q(
                            unit='°F',
                            measurement_value__gte=-148,
                            measurement_value__lte=212,
                        )
                    )
                ),
                name='healthrec_valid_temperature',
            ),
        ]

    def clean(self):
        super().clean()
        errors = {}
        record_type = self.record_type

        if record_type == self.RecordType.BLOOD_PRESSURE:
            if self.systolic is None:
                errors['systolic'] = 'Enter the systolic blood pressure.'
            if self.diastolic is None:
                errors['diastolic'] = 'Enter the diastolic blood pressure.'
            if self.measurement_value is not None:
                errors['measurement_value'] = 'Blood pressure uses separate systolic and diastolic values.'
            if self.unit != self.Unit.MMHG:
                errors['unit'] = 'Blood pressure must use mmHg.'
            if (
                self.systolic is not None
                and self.diastolic is not None
                and self.systolic <= self.diastolic
            ):
                errors['systolic'] = 'Systolic pressure must be greater than diastolic pressure.'
        elif record_type in {
            self.RecordType.HEART_RATE,
            self.RecordType.BLOOD_GLUCOSE,
            self.RecordType.BODY_TEMPERATURE,
        }:
            if self.systolic is not None:
                errors['systolic'] = 'Systolic pressure only applies to blood pressure records.'
            if self.diastolic is not None:
                errors['diastolic'] = 'Diastolic pressure only applies to blood pressure records.'
            if self.measurement_value is None:
                errors['measurement_value'] = 'Enter a measurement value.'

            expected_units = {
                self.RecordType.HEART_RATE: {self.Unit.BPM},
                self.RecordType.BLOOD_GLUCOSE: {self.Unit.MG_DL},
                self.RecordType.BODY_TEMPERATURE: {
                    self.Unit.CELSIUS,
                    self.Unit.FAHRENHEIT,
                },
            }
            if self.unit not in expected_units[record_type]:
                errors['unit'] = 'Select a unit that matches the record type.'

            if self.measurement_value is not None:
                value_limits = {
                    self.RecordType.HEART_RATE: (0, 1000),
                    self.RecordType.BLOOD_GLUCOSE: (0, 10000),
                }
                if record_type in value_limits:
                    lower, upper = value_limits[record_type]
                    if not lower < self.measurement_value <= upper:
                        errors['measurement_value'] = 'Enter a technically valid measurement value.'
                elif record_type == self.RecordType.BODY_TEMPERATURE:
                    limits = {
                        self.Unit.CELSIUS: (-100, 100),
                        self.Unit.FAHRENHEIT: (-148, 212),
                    }
                    lower, upper = limits.get(self.unit, (None, None))
                    if lower is not None and not lower <= self.measurement_value <= upper:
                        errors['measurement_value'] = 'Enter a technically valid temperature.'

        if self.recorded_at:
            recorded_at = self.recorded_at
            if timezone.is_naive(recorded_at):
                recorded_at = timezone.make_aware(recorded_at, timezone.get_current_timezone())
            if recorded_at > timezone.now():
                errors['recorded_at'] = 'Measurement date and time cannot be in the future.'

        if errors:
            raise ValidationError(errors)

    def save(self, *args, **kwargs):
        self.full_clean()
        return super().save(*args, **kwargs)

    @property
    def measurement_summary(self):
        if self.record_type == self.RecordType.BLOOD_PRESSURE:
            return f'{self.systolic}/{self.diastolic} {self.Unit.MMHG}'
        return f'{self.measurement_value} {self.unit}'

    def __str__(self):
        return f'{self.get_record_type_display()} — {self.recorded_at:%Y-%m-%d %H:%M}'
