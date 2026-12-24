import re
from dataclasses import dataclass

from .glossary import MEDICAL_TERMS, MedicalTermExplanation


_MAX_TERM_LENGTH = 100
_ALIASES = {
    'bp': 'blood pressure',
    'blood pressure reading': 'blood pressure',
    'systolic': 'systolic blood pressure',
    'systolic bp': 'systolic blood pressure',
    'systolic pressure': 'systolic blood pressure',
    'diastolic': 'diastolic blood pressure',
    'diastolic bp': 'diastolic blood pressure',
    'diastolic pressure': 'diastolic blood pressure',
    'pulse': 'heart rate',
    'pulse rate': 'heart rate',
    'glucose': 'blood glucose',
    'blood sugar': 'blood glucose',
    'temperature': 'body temperature',
    'body mass index': 'bmi (body mass index)',
    'bmi': 'bmi (body mass index)',
    'haemoglobin': 'hemoglobin',
    'hba1c': 'hba1c (hemoglobin a1c)',
    'hb a1c': 'hba1c (hemoglobin a1c)',
    'hemoglobin a1c': 'hba1c (hemoglobin a1c)',
    'haemoglobin a1c': 'hba1c (hemoglobin a1c)',
    'a1c': 'hba1c (hemoglobin a1c)',
    'glycated hemoglobin': 'hba1c (hemoglobin a1c)',
    'glycosylated hemoglobin': 'hba1c (hemoglobin a1c)',
    'estimated average glucose': 'estimated average glucose (eag)',
    'eag': 'estimated average glucose (eag)',
    'estimated avg glucose': 'estimated average glucose (eag)',
    'mean blood glucose': 'estimated average glucose (eag)',
    'hdl': 'hdl (high density lipoprotein)',
    'hdl cholesterol': 'hdl (high density lipoprotein)',
    'high density lipoprotein': 'hdl (high density lipoprotein)',
    'ldl': 'ldl (low density lipoprotein)',
    'ldl cholesterol': 'ldl (low density lipoprotein)',
    'low density lipoprotein': 'ldl (low density lipoprotein)',
    'triglyceride': 'triglycerides',
}


@dataclass(frozen=True, slots=True)
class TerminologyLookupResult:
    found: bool
    explanation: MedicalTermExplanation | None
    message: str


def _normalize_term(term: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', term.casefold()).strip()


def _build_term_lookup() -> dict[str, MedicalTermExplanation]:
    lookup = {_normalize_term(entry.term): entry for entry in MEDICAL_TERMS}
    for alias, canonical_term in _ALIASES.items():
        normalized_canonical = _normalize_term(canonical_term)
        lookup[_normalize_term(alias)] = lookup[normalized_canonical]
    return lookup


_TERM_LOOKUP = _build_term_lookup()


def explain_medical_term(term: str) -> TerminologyLookupResult:
    """Return a curated explanation for a supported term, without generating content."""
    if not isinstance(term, str):
        raise TypeError('The medical term must be a string.')

    if len(term) > _MAX_TERM_LENGTH:
        raise ValueError(
            f'The medical term cannot be longer than {_MAX_TERM_LENGTH} characters.'
        )

    term = term.strip()
    if not term:
        raise ValueError('The medical term cannot be empty.')

    normalized_term = _normalize_term(term)
    canonical_term = _ALIASES.get(normalized_term)
    lookup_term = _normalize_term(canonical_term) if canonical_term else normalized_term
    explanation = _TERM_LOOKUP.get(lookup_term)
    if explanation is None:
        return TerminologyLookupResult(
            found=False,
            explanation=None,
            message='No curated explanation is available for this term.',
        )

    return TerminologyLookupResult(
        found=True,
        explanation=explanation,
        message='A curated explanation is available.',
    )
