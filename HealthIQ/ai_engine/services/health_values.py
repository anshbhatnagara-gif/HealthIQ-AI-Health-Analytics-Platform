from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

from health_records.models import HealthRecord

from .glossary import CLINICAL_CONTEXT_NOTICE, MedicalTermExplanation
from .terminology import explain_medical_term


_EDUCATIONAL_DISCLAIMER = (
    f'{CLINICAL_CONTEXT_NOTICE} This information is educational only; it is '
    'not a diagnosis or treatment recommendation.'
)
_INVALID_RECORD_MESSAGE = (
    'This measurement cannot be explained because its saved values or units '
    'are incomplete or invalid.'
)
_UNSUPPORTED_RECORD_MESSAGE = (
    'A curated explanation is not available for this measurement type.'
)
_MISSING_VALUE_MESSAGE = 'This record is missing a required measurement value.'


@dataclass(frozen=True, slots=True)
class ExplainedMeasurement:
    term: MedicalTermExplanation
    recorded_value: str
    unit: str


@dataclass(frozen=True, slots=True)
class HealthValueExplanation:
    term: MedicalTermExplanation
    summary: str
    measurements: tuple[ExplainedMeasurement, ...]
    context_notes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class HealthValueExplanationResult:
    status: Literal['explained', 'invalid', 'unsupported']
    explanation: HealthValueExplanation | None
    message: str
    disclaimer: str = _EDUCATIONAL_DISCLAIMER

    @property
    def success(self) -> bool:
        return self.status == 'explained' and self.explanation is not None


def _failure(
    status: Literal['invalid', 'unsupported'],
    message: str,
) -> HealthValueExplanationResult:
    return HealthValueExplanationResult(
        status=status,
        explanation=None,
        message=message,
    )


def _finite_decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, float)):
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return number if number.is_finite() else None


def _term(term: str) -> MedicalTermExplanation | None:
    result = explain_medical_term(term)
    if not result.found:
        return None
    return result.explanation


def _success(
    *,
    term: MedicalTermExplanation,
    summary: str,
    measurements: tuple[ExplainedMeasurement, ...],
    context_notes: tuple[str, ...],
) -> HealthValueExplanationResult:
    return HealthValueExplanationResult(
        status='explained',
        explanation=HealthValueExplanation(
            term=term,
            summary=summary,
            measurements=measurements,
            context_notes=context_notes,
        ),
        message='A curated explanation is available.',
    )


def _explain_blood_pressure(
    record: HealthRecord,
) -> HealthValueExplanationResult:
    if record.unit != HealthRecord.Unit.MMHG or record.measurement_value is not None:
        return _failure('invalid', _INVALID_RECORD_MESSAGE)

    systolic = record.systolic
    diastolic = record.diastolic
    if systolic is None or diastolic is None:
        return _failure('invalid', _MISSING_VALUE_MESSAGE)
    if (
        isinstance(systolic, bool)
        or not isinstance(systolic, int)
        or isinstance(diastolic, bool)
        or not isinstance(diastolic, int)
        or not 1 <= systolic <= 500
        or not 1 <= diastolic <= 400
        or systolic <= diastolic
    ):
        return _failure('invalid', _INVALID_RECORD_MESSAGE)

    blood_pressure = _term('Blood pressure')
    systolic_term = _term('Systolic blood pressure')
    diastolic_term = _term('Diastolic blood pressure')
    if blood_pressure is None or systolic_term is None or diastolic_term is None:
        return _failure('unsupported', _UNSUPPORTED_RECORD_MESSAGE)

    return _success(
        term=blood_pressure,
        summary='This record contains a paired blood pressure measurement.',
        measurements=(
            ExplainedMeasurement(systolic_term, str(systolic), record.unit),
            ExplainedMeasurement(diastolic_term, str(diastolic), record.unit),
        ),
        context_notes=(
            'The systolic and diastolic values are shown separately and are not '
            'assigned a clinical category.',
        ),
    )


def _explain_single_measurement(
    record: HealthRecord,
    *,
    term_name: str,
    expected_unit: str,
    summary: str,
    context_notes: tuple[str, ...],
    minimum: Decimal,
    maximum: Decimal,
    minimum_inclusive: bool,
) -> HealthValueExplanationResult:
    if (
        record.systolic is not None
        or record.diastolic is not None
        or not isinstance(record.unit, str)
        or record.unit != expected_unit
    ):
        return _failure('invalid', _INVALID_RECORD_MESSAGE)
    if record.measurement_value is None:
        return _failure('invalid', _MISSING_VALUE_MESSAGE)

    value = _finite_decimal(record.measurement_value)
    if value is None:
        return _failure('invalid', _INVALID_RECORD_MESSAGE)
    above_minimum = value >= minimum if minimum_inclusive else value > minimum
    if not above_minimum or value > maximum:
        return _failure('invalid', _INVALID_RECORD_MESSAGE)

    term = _term(term_name)
    if term is None:
        return _failure('unsupported', _UNSUPPORTED_RECORD_MESSAGE)

    return _success(
        term=term,
        summary=summary,
        measurements=(
            ExplainedMeasurement(
                term=term,
                recorded_value=format(value, 'f'),
                unit=record.unit,
            ),
        ),
        context_notes=context_notes,
    )


def explain_health_record(record: HealthRecord) -> HealthValueExplanationResult:
    """Build a neutral explanation from one already-loaded HealthRecord."""
    if not isinstance(record, HealthRecord):
        return _failure('invalid', _INVALID_RECORD_MESSAGE)
    if not isinstance(record.record_type, str):
        return _failure('invalid', _INVALID_RECORD_MESSAGE)

    if record.record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
        return _explain_blood_pressure(record)
    if record.record_type == HealthRecord.RecordType.HEART_RATE:
        return _explain_single_measurement(
            record,
            term_name='Heart rate',
            expected_unit=HealthRecord.Unit.BPM,
            summary='This is the heart-rate value recorded in this entry.',
            context_notes=(
                'The record does not indicate whether this was measured at '
                'rest or during activity.',
            ),
            minimum=Decimal('0'),
            maximum=Decimal('1000'),
            minimum_inclusive=False,
        )
    if record.record_type == HealthRecord.RecordType.BLOOD_GLUCOSE:
        return _explain_single_measurement(
            record,
            term_name='Blood glucose',
            expected_unit=HealthRecord.Unit.MG_DL,
            summary='This is the blood-glucose value recorded in this entry.',
            context_notes=(
                'Meal timing is not available in this record; fasting or '
                'post-meal status is not inferred.',
            ),
            minimum=Decimal('0'),
            maximum=Decimal('10000'),
            minimum_inclusive=False,
        )
    if record.record_type == HealthRecord.RecordType.BODY_TEMPERATURE:
        if not isinstance(record.unit, str):
            return _failure('invalid', _INVALID_RECORD_MESSAGE)
        limits = {
            HealthRecord.Unit.CELSIUS: (Decimal('-100'), Decimal('100')),
            HealthRecord.Unit.FAHRENHEIT: (Decimal('-148'), Decimal('212')),
        }
        temperature_limits = limits.get(record.unit)
        if temperature_limits is None:
            return _failure('invalid', _INVALID_RECORD_MESSAGE)
        minimum, maximum = temperature_limits
        return _explain_single_measurement(
            record,
            term_name='Body temperature',
            expected_unit=record.unit,
            summary='This is the body-temperature value recorded in this entry.',
            context_notes=(
                'The value is shown in its original unit without conversion or '
                'clinical classification.',
            ),
            minimum=minimum,
            maximum=maximum,
            minimum_inclusive=True,
        )

    return _failure('unsupported', _UNSUPPORTED_RECORD_MESSAGE)
