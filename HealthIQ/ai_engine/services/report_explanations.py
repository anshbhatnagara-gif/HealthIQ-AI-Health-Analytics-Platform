from dataclasses import dataclass
import re
from typing import Literal

from report_analyzer.constants import MAX_EXTRACTED_TEXT_CHARACTERS

from .glossary import CLINICAL_CONTEXT_NOTICE, MedicalTermExplanation
from .terminology import explain_medical_term


_DISCLAIMER = (
    f'{CLINICAL_CONTEXT_NOTICE} This information is educational only; it is '
    'not a diagnosis or treatment recommendation.'
)
_PAGE_PROVENANCE_NOTE = (
    'Page numbers are unavailable because stored extracted text does not '
    'preserve page-level provenance.'
)
_OCR_UNCERTAINTY_NOTICE = (
    'This text was extracted using local OCR, which may misread digits, '
    'decimals, and units. Verify every value against your original file.'
)
_MAX_EVIDENCE_EXCERPT_CHARACTERS = 320
_NUMBER_PATTERN = re.compile(
    r'^\s*(?:[:=]\s*)?'
    r'(?P<value>[+-]?(?:\d+(?:[.,]\d+)*|\.\d+)'
    r'(?:\s*/\s*[+-]?(?:\d+(?:[.,]\d+)*|\.\d+))?)'
)
_UNKNOWN_UNIT_PATTERN = re.compile(
    r'^\s*(?P<unit>[A-Za-z°ºµμ%][A-Za-z0-9°ºµμ%/²._-]*)'
)
_DIGIT_PATTERN = re.compile(r'\d')


@dataclass(frozen=True, slots=True)
class _TermSpec:
    glossary_term: str
    aliases: tuple[str, ...]
    units: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Candidate:
    term: MedicalTermExplanation
    status: Literal['explained', 'ambiguous', 'missing_value', 'missing_unit']
    value_text: str | None
    unit_text: str | None
    evidence_excerpt: str
    uncertainty: str | None


@dataclass(frozen=True, slots=True)
class ReportExplanationEntry:
    term: MedicalTermExplanation
    status: Literal['explained', 'ambiguous', 'missing_value', 'missing_unit']
    value_text: str | None
    unit_text: str | None
    evidence_excerpts: tuple[str, ...]
    uncertainty: str | None
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class ReportExplanationResult:
    status: Literal[
        'ready',
        'no_text',
        'ambiguous',
        'unsupported',
        'too_large',
        'failed',
        'not_ready',
        'invalid_input',
    ]
    entries: tuple[ReportExplanationEntry, ...]
    message: str
    page_provenance_note: str | None = None
    ocr_notice: str | None = None
    disclaimer: str = _DISCLAIMER


_TERM_SPECS = (
    _TermSpec(
        'Blood pressure',
        (r'blood\s+pressure\s+reading', r'blood\s+pressure', r'bp'),
        (r'mm\s*Hg',),
    ),
    _TermSpec(
        'Systolic blood pressure',
        (
            r'systolic\s+blood\s+pressure',
            r'systolic\s+pressure',
            r'systolic\s+bp',
            r'systolic',
        ),
        (r'mm\s*Hg',),
    ),
    _TermSpec(
        'Diastolic blood pressure',
        (
            r'diastolic\s+blood\s+pressure',
            r'diastolic\s+pressure',
            r'diastolic\s+bp',
            r'diastolic',
        ),
        (r'mm\s*Hg',),
    ),
    _TermSpec(
        'Heart rate',
        (r'heart\s+rate', r'pulse\s+rate', r'pulse'),
        (r'beats\s+per\s+minute', r'beats\s*/\s*min', r'b\s*/\s*min', r'bpm'),
    ),
    _TermSpec(
        'Estimated average glucose (eAG)',
        (
            r'estimated\s+average\s+glucose(?:\s*\(\s*eag\s*\))?',
            r'estimated\s+avg\.?\s+glucose',
            r'mean\s+blood\s+glucose',
            r'eag',
        ),
        (r'mg\s*/\s*dL', r'mmol\s*/\s*L'),
    ),
    _TermSpec(
        'Blood glucose',
        (r'blood\s+glucose', r'blood\s+sugar', r'glucose'),
        (r'mg\s*/\s*dL', r'mmol\s*/\s*L'),
    ),
    _TermSpec(
        'Body temperature',
        (r'body\s+temperature', r'temperature', r'temp'),
        (
            r'(?:°|º)\s*C',
            r'(?:°|º)\s*F',
            r'degrees?\s+C',
            r'degrees?\s+F',
            r'C',
            r'F',
        ),
    ),
    _TermSpec(
        'BMI (body mass index)',
        (r'bmi(?:\s*\(\s*body\s+mass\s+index\s*\))?', r'body\s+mass\s+index'),
        (r'kg\s*/\s*m(?:²|2)',),
    ),
    _TermSpec(
        'Cholesterol',
        (r'cholesterol',),
        (r'mg\s*/\s*dL', r'mmol\s*/\s*L'),
    ),
    _TermSpec(
        'HbA1C (hemoglobin A1C)',
        (
            r'glycated\s+h(?:a)?emoglobin',
            r'glycosylated\s+h(?:a)?emoglobin',
            r'h(?:a)?emoglobin\s+a1c',
            r'hb\s*a1c',
            r'hba1c',
            r'a1c',
        ),
        (r'%', r'percent', r'mmol\s*/\s*mol'),
    ),
    _TermSpec(
        'Hemoglobin',
        (r'hemoglobin', r'haemoglobin', r'hgb', r'hb'),
        (r'g\s*/\s*dL', r'g\s*/\s*L'),
    ),
    _TermSpec(
        'HDL (high-density lipoprotein)',
        (
            r'hdl(?:\s+cholesterol|\s*\(\s*high[- ]density\s+lipoprotein\s*\))?',
            r'high[- ]density\s+lipoprotein',
        ),
        (r'mg\s*/\s*dL', r'mmol\s*/\s*L'),
    ),
    _TermSpec(
        'LDL (low-density lipoprotein)',
        (
            r'ldl(?:\s+cholesterol|\s*\(\s*low[- ]density\s+lipoprotein\s*\))?',
            r'low[- ]density\s+lipoprotein',
        ),
        (r'mg\s*/\s*dL', r'mmol\s*/\s*L'),
    ),
    _TermSpec(
        'Triglycerides',
        (r'triglycerides?',),
        (r'mg\s*/\s*dL', r'mmol\s*/\s*L'),
    ),
)


def _build_label_pattern():
    aliases = [
        (len(alias), spec, alias)
        for spec in _TERM_SPECS
        for alias in spec.aliases
    ]
    aliases.sort(key=lambda item: item[0], reverse=True)

    named_aliases = []
    specs_by_group = {}
    for index, (_, spec, alias) in enumerate(aliases):
        group_name = f'label_{index}'
        named_aliases.append(f'(?P<{group_name}>{alias})')
        specs_by_group[group_name] = spec

    pattern = re.compile(
        r'(?<![A-Za-z0-9])(?:'
        + '|'.join(named_aliases)
        + r')(?![A-Za-z0-9])',
        re.IGNORECASE,
    )
    return pattern, specs_by_group


_LABEL_PATTERN, _SPECS_BY_GROUP = _build_label_pattern()


def _unit_pattern(spec: _TermSpec) -> re.Pattern[str]:
    alternatives = sorted(spec.units, key=len, reverse=True)
    return re.compile(
        r'^\s*(?P<unit>(?:'
        + '|'.join(alternatives)
        + r'))(?![A-Za-z0-9])',
        re.IGNORECASE,
    )


_UNIT_PATTERNS = {
    spec.glossary_term: _unit_pattern(spec)
    for spec in _TERM_SPECS
}


def _term_for(spec: _TermSpec) -> MedicalTermExplanation | None:
    result = explain_medical_term(spec.glossary_term)
    return result.explanation if result.found else None


def _excerpt(line: str, start: int, end: int) -> str:
    excerpt = line[start:end].strip()
    if len(excerpt) <= _MAX_EVIDENCE_EXCERPT_CHARACTERS:
        return excerpt
    return excerpt[:_MAX_EVIDENCE_EXCERPT_CHARACTERS - 3] + '...'


def _valid_number_format(value_text: str, *, allow_pair: bool) -> bool:
    parts = value_text.split('/')
    if len(parts) > 1 and not allow_pair:
        return False

    for part in parts:
        part = part.strip()
        if ',' in part or part.count('.') > 1:
            return False
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)', part):
            return False
        if '.' in part:
            integer, fractional = part.split('.', 1)
            if len(fractional) == 3 and len(integer.lstrip('+-')) <= 3:
                return False
    return True


def _parse_mention(
    line: str,
    match: re.Match[str],
    spec: _TermSpec,
    next_label_start: int,
) -> _Candidate | None:
    term = _term_for(spec)
    if term is None:
        return None

    segment_end = next_label_start
    tail = line[match.end():segment_end]
    number_match = _NUMBER_PATTERN.match(tail)
    if number_match is None:
        return _Candidate(
            term=term,
            status='missing_value',
            value_text=None,
            unit_text=None,
            evidence_excerpt=_excerpt(line, match.start(), match.end()),
            uncertainty='No value was found immediately after this term on the same line.',
        )

    value_text = number_match.group('value')
    value_end = match.end() + number_match.end('value')
    remaining = line[value_end:segment_end]
    unit_match = _UNIT_PATTERNS[spec.glossary_term].match(remaining)
    allow_pair = spec.glossary_term == 'Blood pressure'
    number_is_unambiguous = _valid_number_format(
        value_text,
        allow_pair=allow_pair,
    )

    if unit_match is None:
        unknown_unit_match = _UNKNOWN_UNIT_PATTERN.match(remaining)
        extra_number = _DIGIT_PATTERN.search(remaining)
        if not number_is_unambiguous or extra_number or unknown_unit_match:
            end = value_end
            if unknown_unit_match:
                end = value_end + unknown_unit_match.end()
            elif extra_number:
                end = value_end + extra_number.end()
            return _Candidate(
                term=term,
                status='ambiguous',
                value_text=None,
                unit_text=None,
                evidence_excerpt=_excerpt(line, match.start(), end),
                uncertainty=(
                    'The value format or adjacent unit text is ambiguous; no '
                    'value or unit was selected.'
                ),
            )
        return _Candidate(
            term=term,
            status='missing_unit',
            value_text=value_text,
            unit_text=None,
            evidence_excerpt=_excerpt(line, match.start(), value_end),
            uncertainty='No supported unit was found beside the reported value.',
        )

    unit_text = unit_match.group('unit')
    unit_end = value_end + unit_match.end()
    extra_number = _DIGIT_PATTERN.search(line[unit_end:segment_end])
    if not number_is_unambiguous or extra_number:
        end = unit_end + extra_number.end() if extra_number else unit_end
        return _Candidate(
            term=term,
            status='ambiguous',
            value_text=None,
            unit_text=None,
            evidence_excerpt=_excerpt(line, match.start(), end),
            uncertainty=(
                'The number formatting or additional nearby numeric text is '
                'ambiguous; no value or unit was selected.'
            ),
        )

    return _Candidate(
        term=term,
        status='explained',
        value_text=value_text,
        unit_text=unit_text,
        evidence_excerpt=_excerpt(line, match.start(), unit_end),
        uncertainty=None,
    )


def _combine_candidates(candidates: list[_Candidate]) -> ReportExplanationEntry:
    first = candidates[0]
    excerpts = tuple(candidate.evidence_excerpt for candidate in candidates)
    signatures = {
        (
            candidate.status,
            candidate.value_text,
            candidate.unit_text,
            candidate.uncertainty,
        )
        for candidate in candidates
    }

    if len(signatures) == 1 and first.status != 'ambiguous':
        return ReportExplanationEntry(
            term=first.term,
            status=first.status,
            value_text=first.value_text,
            unit_text=first.unit_text,
            evidence_excerpts=excerpts,
            uncertainty=first.uncertainty,
        )

    return ReportExplanationEntry(
        term=first.term,
        status='ambiguous',
        value_text=None,
        unit_text=None,
        evidence_excerpts=excerpts,
        uncertainty=(
            'Multiple mentions conflict or cannot be paired confidently; no '
            'single value or unit was selected.'
        ),
    )


def _result(
    status: Literal['ready', 'no_text', 'ambiguous', 'unsupported', 'too_large'],
    entries: tuple[ReportExplanationEntry, ...],
    message: str,
    *,
    ocr_used: bool = False,
) -> ReportExplanationResult:
    return ReportExplanationResult(
        status=status,
        entries=entries,
        message=message,
        page_provenance_note=_PAGE_PROVENANCE_NOTE,
        ocr_notice=_OCR_UNCERTAINTY_NOTICE if ocr_used else None,
    )


def _candidate_from_structured_row(row: dict[str, object]) -> tuple[str, _Candidate] | None:
    if not isinstance(row, dict):
        return None
    test_name = str(row.get('test_name') or '').strip()
    if not test_name:
        return None

    match = _LABEL_PATTERN.search(test_name)
    if match is None:
        return None
    spec = _SPECS_BY_GROUP[match.lastgroup]
    term = _term_for(spec)
    if term is None:
        return None

    review_status = str(row.get('review_status') or '').strip()
    value_raw = row.get('value')
    unit_raw = row.get('unit')
    value_text = str(value_raw).strip() if value_raw not in (None, '') else None
    unit_text = str(unit_raw).strip() if unit_raw not in (None, '') else None
    source_line = str(row.get('source_line') or test_name).strip()
    excerpt = (
        source_line
        if len(source_line) <= _MAX_EVIDENCE_EXCERPT_CHARACTERS
        else source_line[:_MAX_EVIDENCE_EXCERPT_CHARACTERS - 3] + '...'
    )
    uncertainty_note = str(row.get('uncertainty') or '').strip()

    if review_status in {'low_confidence', 'manual_review_required'}:
        return (
            spec.glossary_term,
            _Candidate(
                term=term,
                status='ambiguous',
                value_text=None,
                unit_text=None,
                evidence_excerpt=excerpt,
                uncertainty=(
                    uncertainty_note
                    or 'Manual review is required before this value can be explained.'
                ),
            ),
        )

    if value_text is None:
        return (
            spec.glossary_term,
            _Candidate(
                term=term,
                status='missing_value',
                value_text=None,
                unit_text=None,
                evidence_excerpt=excerpt,
                uncertainty=uncertainty_note or 'No result value was matched for this test.',
            ),
        )

    allow_pair = spec.glossary_term == 'Blood pressure'
    if not _valid_number_format(value_text, allow_pair=allow_pair):
        return (
            spec.glossary_term,
            _Candidate(
                term=term,
                status='ambiguous',
                value_text=None,
                unit_text=None,
                evidence_excerpt=excerpt,
                uncertainty=(
                    uncertainty_note
                    or 'The reported value format requires manual review; no value was selected.'
                ),
            ),
        )

    if unit_text is None:
        return (
            spec.glossary_term,
            _Candidate(
                term=term,
                status='missing_unit',
                value_text=value_text,
                unit_text=None,
                evidence_excerpt=excerpt,
                uncertainty=uncertainty_note or 'No supported unit was found for this reported value.',
            ),
        )

    if not _UNIT_PATTERNS[spec.glossary_term].fullmatch(unit_text):
        return (
            spec.glossary_term,
            _Candidate(
                term=term,
                status='ambiguous',
                value_text=None,
                unit_text=None,
                evidence_excerpt=excerpt,
                uncertainty=(
                    'The reported unit is not supported for this term; manual review is required.'
                ),
            ),
        )

    return (
        spec.glossary_term,
        _Candidate(
            term=term,
            status='explained',
            value_text=value_text,
            unit_text=unit_text,
            evidence_excerpt=excerpt,
            uncertainty=None,
        ),
    )


def explain_report_text(
    extracted_text: str,
    *,
    ocr_used: bool = False,
    structured_rows: list[dict[str, object]] | tuple[dict[str, object], ...] | None = None,
) -> ReportExplanationResult:
    """Explain only explicit, supported mentions in bounded extracted report text."""
    if not isinstance(extracted_text, str):
        return ReportExplanationResult(
            status='invalid_input',
            entries=(),
            message='Extracted report content must be text.',
        )
    if len(extracted_text) > MAX_EXTRACTED_TEXT_CHARACTERS:
        return _result(
            'too_large',
            (),
            'Extracted text exceeds the supported explanation limit; no text was truncated.',
            ocr_used=ocr_used,
        )
    if not extracted_text.strip() and not structured_rows:
        return ReportExplanationResult(
            status='no_text',
            entries=(),
            message='No extracted report text is available to explain.',
            ocr_notice=_OCR_UNCERTAINTY_NOTICE if ocr_used else None,
        )

    grouped_candidates: dict[str | tuple[str, str], list[_Candidate]] = {}
    if structured_rows:
        for row in structured_rows:
            parsed = _candidate_from_structured_row(row)
            if parsed is not None:
                glossary_term, candidate = parsed
                # Distinct test labels sharing a glossary concept (e.g. Fasting vs PP glucose)
                # are separate clinical measurements and must not collide as conflicting duplicates.
                normalized_test = re.sub(
                    r'\s+',
                    ' ',
                    str(row.get('test_name') or '').strip().casefold(),
                )
                group_key = (glossary_term, normalized_test)
                grouped_candidates.setdefault(group_key, []).append(candidate)

    if not grouped_candidates and extracted_text.strip():
        for line in extracted_text.splitlines():
            matches = list(_LABEL_PATTERN.finditer(line))
            for index, match in enumerate(matches):
                spec = _SPECS_BY_GROUP[match.lastgroup]
                next_label_start = (
                    matches[index + 1].start()
                    if index + 1 < len(matches)
                    else len(line)
                )
                candidate = _parse_mention(line, match, spec, next_label_start)
                if candidate is not None:
                    grouped_candidates.setdefault(spec.glossary_term, []).append(candidate)

    if not grouped_candidates:
        return _result(
            'unsupported',
            (),
            'No supported medical terms were identified in the extracted text.',
            ocr_used=ocr_used,
        )

    entries = tuple(
        _combine_candidates(candidates)
        for candidates in grouped_candidates.values()
    )
    if any(entry.status != 'explained' for entry in entries):
        return _result(
            'ambiguous',
            entries,
            'Some supported mentions require manual review and were not explained automatically.',
            ocr_used=ocr_used,
        )
    return _result(
        'ready',
        entries,
        'Supported terms and reported values were matched from the extracted text.',
        ocr_used=ocr_used,
    )


def report_explanation_fallback(
    status: Literal['no_text', 'failed', 'not_ready'],
) -> ReportExplanationResult:
    """Build a safe detail-page fallback without reading a report or its file."""
    messages = {
        'no_text': 'No extracted report text is available to explain.',
        'failed': 'Report text extraction did not complete; no explanation is available.',
        'not_ready': 'Report processing is not complete; no explanation is available.',
    }
    if status not in messages:
        raise ValueError('Unsupported report explanation fallback status.')
    return ReportExplanationResult(
        status=status,
        entries=(),
        message=messages[status],
    )
