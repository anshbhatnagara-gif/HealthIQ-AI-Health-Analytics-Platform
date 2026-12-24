from dataclasses import asdict, dataclass
import re

from .ocr import LOW_OCR_CONFIDENCE_THRESHOLD, OcrLine

_MAX_STRUCTURED_ROWS = 200
_UNIT_TOKEN_PATTERN = re.compile(
    r'^(?:'
    r'mm\s*Hg|'
    r'beats\s*/\s*min|beats\s+per\s+minute|b\s*/\s*min|bpm|'
    r'mg\s*/\s*dL|mmol\s*/\s*L|mmol\s*/\s*mol|'
    r'g\s*/\s*dL|g\s*/\s*L|'
    r'kg\s*/\s*m(?:²|2)|'
    r'(?:°|º)\s*[CF]|degrees?\s+[CF]|'
    r'mEq\s*/\s*L|IU\s*/\s*L|U\s*/\s*L|'
    r'ng\s*/\s*mL|pg\s*/\s*mL|ng\s*/\s*dL|'
    r'(?:µ|μ|u)IU\s*/\s*mL|(?:µ|μ|u)mol\s*/\s*L|'
    r'cells\s*/\s*mcL|million\s*/\s*mcL|thousands\s*/\s*mcL|'
    r'%|percent'
    r')$',
    re.IGNORECASE,
)
_FLAG_PATTERN = re.compile(r'^(?:H|L|HIGH|LOW|CRIT|CRITICAL|\*)$', re.IGNORECASE)
_RANGE_UNIT_SUFFIX = (
    r'(?:\s*(?:%|percent|mg\s*/\s*dL|mmol\s*/\s*L|mmol\s*/\s*mol|g\s*/\s*dL|g\s*/\s*L|mm\s*Hg|bpm))?'
)
_RANGE_EXPR = (
    r'(?:'
    r'[+-]?\d+(?:\.\d+)?' + _RANGE_UNIT_SUFFIX + r'\s*(?:-|–|—|to)\s*[+-]?\d+(?:\.\d+)?' + _RANGE_UNIT_SUFFIX
    + r'|(?:<=|>=|<|>|≤|≥)\s*[+-]?\d+(?:\.\d+)?' + _RANGE_UNIT_SUFFIX
    + r'|(?:less\s+than(?:\s+or\s+equal\s+to)?|'
    + r'greater\s+than(?:\s+or\s+equal\s+to)?|'
    + r'more\s+than|'
    + r'not\s+more\s+than|'
    + r'not\s+less\s+than|'
    + r'up\s+to|'
    + r'at\s+least|'
    + r'below|'
    + r'above|'
    + r'under|'
    + r'over)\s+[+-]?\d+(?:\.\d+)?' + _RANGE_UNIT_SUFFIX
    + r')'
)
_REFERENCE_RANGE_PATTERN = re.compile(
    r'^(?:ref(?:erence)?\s*(?:range|interval|val(?:ue)?s?)?\s*[:=]?\s*)?'
    + _RANGE_EXPR
    + r'$',
    re.IGNORECASE,
)
_VALUE_PATTERN = re.compile(
    r'^(?P<ineq>(?:<=|>=|<|>|≤|≥)\s*)?'
    r'(?P<num>[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
    r'(?:\s*/\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+))?)$'
)
_ATTACHED_VALUE_UNIT_PATTERN = re.compile(
    r'^(?P<value>(?:(?:<=|>=|<|>|≤|≥)\s*)?[+-]?(?:\d+(?:\.\d+)?|\.\d+)'
    r'(?:\s*/\s*[+-]?(?:\d+(?:\.\d+)?|\.\d+))?)'
    r'\s*(?P<unit>'
    r'mm\s*Hg|beats\s*/\s*min|beats\s+per\s+minute|b\s*/\s*min|bpm|'
    r'mg\s*/\s*dL|mmol\s*/\s*L|mmol\s*/\s*mol|g\s*/\s*dL|g\s*/\s*L|'
    r'kg\s*/\s*m(?:²|2)|(?:°|º)\s*[CF]|degrees?\s+[CF]|'
    r'mEq\s*/\s*L|IU\s*/\s*L|U\s*/\s*L|ng\s*/\s*mL|pg\s*/\s*mL|ng\s*/\s*dL|'
    r'(?:µ|μ|u)IU\s*/\s*mL|(?:µ|μ|u)mol\s*/\s*L|'
    r'cells\s*/\s*mcL|million\s*/\s*mcL|thousands\s*/\s*mcL|%|percent'
    r')$',
    re.IGNORECASE,
)
_LEADING_ROW_INDEX = re.compile(r'^\s*\d+[.)]\s+')
_INLINE_LAB_PATTERN = re.compile(
    r'^(?:\d+[.)]\s+)?'
    r'(?P<test>[A-Za-z][A-Za-z0-9 ()/,.\-]{1,79}?)'
    r'\s*(?:[:=]\s*|\s+)'
    r'(?P<value>(?:(?:<=|>=|<|>|≤|≥)\s*)?[+-]?(?:\d+(?:[.,]\d+)?|\.\d+)'
    r'(?:\s*/\s*[+-]?(?:\d+(?:[.,]\d+)?|\.\d+))?)'
    r'(?:\s*(?P<rest>.+))?$',
    re.IGNORECASE,
)
_INLINE_UNIT_PREFIX_PATTERN = re.compile(
    r'^(?P<unit>'
    r'mm\s*Hg|beats\s*/\s*min|beats\s+per\s+minute|b\s*/\s*min|bpm|'
    r'mg\s*/\s*dL|mmol\s*/\s*L|mmol\s*/\s*mol|g\s*/\s*dL|g\s*/\s*L|'
    r'kg\s*/\s*m(?:²|2)|(?:°|º)\s*[CF]|degrees?\s+[CF]|'
    r'mEq\s*/\s*L|IU\s*/\s*L|U\s*/\s*L|ng\s*/\s*mL|pg\s*/\s*mL|ng\s*/\s*dL|'
    r'(?:µ|μ|u)IU\s*/\s*mL|(?:µ|μ|u)mol\s*/\s*L|'
    r'cells\s*/\s*mcL|million\s*/\s*mcL|thousands\s*/\s*mcL|%|percent'
    r')(?:(?=\s|$)(?:\s+(?P<after>.*))?)$',
    re.IGNORECASE,
)
_UNRECOGNIZED_UNIT_PATTERN = re.compile(r'^[A-Za-z0-9°ºµμ%/²._\-]{1,16}$')
_HEADER_WORDS = {
    'investigation',
    'test',
    'test name',
    'analyte',
    'parameter',
    'result',
    'results',
    'observed value',
    'value',
    'unit',
    'units',
    'bio. ref. interval',
    'ref. interval',
    'reference interval',
    'reference range',
    'normal range',
    'flag',
    'status',
    'remarks',
}
_HAS_LETTER = re.compile(r'[A-Za-z]')
_HAS_DIGIT = re.compile(r'\d')
_NON_RESULT_LABEL_PREFIXES = (
    'patient',
    'name',
    'age',
    'sex',
    'gender',
    'sample',
    'collected',
    'reported',
    'date',
    'time',
    'dr.',
    'doctor',
    'ref by',
    'referred by',
    'lab no',
    'lab id',
    'uhid',
    'mrn',
    'barcode',
    'page ',
    'address',
    'phone',
    'email',
    'signature',
    'sheet:',
)
_OCR_LOOKALIKE_VALUE = re.compile(r'^(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9.,/+-]{1,16}$')
_INLINE_REF_PATTERN = re.compile(
    r'(?:\(\s*)?(?:ref(?:erence)?\s*(?:range|interval|val(?:ue)?s?)?\s*[:=]?\s*)?'
    r'(?P<ref>' + _RANGE_EXPR + r')(?:\s*\))?',
    re.IGNORECASE,
)
_WIDE_SPACE_SPLIT = re.compile(r'\s{2,}')


@dataclass(frozen=True, slots=True)
class StructuredLabRow:
    test_name: str
    value: str | None
    unit: str | None
    reference_range: str | None
    flag: str | None
    confidence: float | None
    review_status: str
    uncertainty: str
    source_line: str
    ocr_source: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _is_header_row(cells: list[str]) -> bool:
    normalized = [re.sub(r'\s+', ' ', cell.strip().casefold()) for cell in cells if cell.strip()]
    if len(normalized) < 2:
        return False
    hits = sum(1 for item in normalized if item in _HEADER_WORDS)
    return hits >= 2


def _is_non_result_label(label: str) -> bool:
    lowered = label.strip().casefold()
    if not lowered or not _HAS_LETTER.search(lowered):
        return True
    if any(lowered.startswith(prefix) for prefix in _NON_RESULT_LABEL_PREFIXES):
        return True
    return False


def _strip_ref_prefix(text: str) -> str:
    return re.sub(
        r'^ref(?:erence)?\s*(?:range|interval|val(?:ue)?s?)?\s*[:=]?\s*',
        '',
        text.strip(),
        flags=re.IGNORECASE,
    ).strip()


def _looks_like_unit_candidate(token: str) -> bool:
    cleaned = token.strip()
    if not cleaned or not _UNRECOGNIZED_UNIT_PATTERN.fullmatch(cleaned):
        return False
    if _FLAG_PATTERN.fullmatch(cleaned):
        return False
    if _VALUE_PATTERN.fullmatch(cleaned):
        return False
    if _REFERENCE_RANGE_PATTERN.fullmatch(cleaned):
        return False
    # Likely a unit if it contains '/' or '%' or 'µ'/'°' or mixes letters with symbols/digits
    if '/' in cleaned or '%' in cleaned or any(ch in cleaned for ch in ('°', 'º', 'µ', 'μ', '²')):
        return True
    if _HAS_LETTER.search(cleaned) and not _HAS_DIGIT.search(cleaned) and len(cleaned) <= 8:
        return True
    return False


def _parse_trailing_rest(rest: str) -> tuple[str | None, str | None, str]:
    """Parse optional reference range and H/L flag from trailing cell text."""
    remaining = rest.strip()
    if not remaining:
        return None, None, ''

    flag: str | None = None
    ref_range: str | None = None

    tokens = remaining.split()
    if tokens and _FLAG_PATTERN.fullmatch(tokens[-1]):
        flag = tokens[-1].upper()
        remaining = ' '.join(tokens[:-1]).strip()

    if remaining:
        ref_match = _INLINE_REF_PATTERN.fullmatch(remaining)
        if ref_match:
            ref_range = ref_match.group('ref').strip()
            remaining = ''
        else:
            tokens = remaining.split()
            if tokens and _FLAG_PATTERN.fullmatch(tokens[0]):
                if flag is None:
                    flag = tokens[0].upper()
                remaining = ' '.join(tokens[1:]).strip()
                if remaining:
                    ref_match = _INLINE_REF_PATTERN.fullmatch(remaining)
                    if ref_match:
                        ref_range = ref_match.group('ref').strip()
                        remaining = ''
    return ref_range, flag, remaining


def _finalize_row(
    *,
    test_name: str,
    value: str | None,
    unit: str | None,
    reference_range: str | None,
    flag: str | None,
    confidence: float | None,
    source_line: str,
    ocr_source: bool,
    uncertainty_reasons: list[str],
    force_manual_review: bool = False,
) -> StructuredLabRow | None:
    cleaned_name = test_name.strip()
    if not cleaned_name:
        return None
    if value is None and unit is None and reference_range is None:
        return None

    low_conf = (
        confidence is not None and confidence < LOW_OCR_CONFIDENCE_THRESHOLD
    )
    if low_conf:
        uncertainty_reasons.append(
            f'Low OCR confidence ({confidence:.2f}); verify against the original report.'
        )

    if low_conf:
        review_status = 'low_confidence'
    elif force_manual_review:
        review_status = 'manual_review_required'
    elif value is None:
        review_status = 'missing_value'
    elif not unit:
        review_status = 'missing_unit'
    else:
        review_status = 'matched'

    return StructuredLabRow(
        test_name=cleaned_name,
        value=value,
        unit=unit,
        reference_range=reference_range,
        flag=flag,
        confidence=round(confidence, 4) if confidence is not None else None,
        review_status=review_status,
        uncertainty=' '.join(uncertainty_reasons),
        source_line=source_line.strip(),
        ocr_source=ocr_source,
    )


def _extract_from_table_cells(
    cells: list[str],
    *,
    source_line: str,
    confidence: float | None,
    ocr_source: bool,
) -> StructuredLabRow | None:
    if _is_header_row(cells):
        return None

    first_cell = _LEADING_ROW_INDEX.sub('', cells[0].strip()).strip()
    if _is_non_result_label(first_cell):
        return None

    test_name = first_cell.rstrip(':=').strip()
    tail_cells = [cell.strip() for cell in cells[1:] if cell.strip()]
    if not tail_cells:
        return None

    flag: str | None = None
    value: str | None = None
    unit: str | None = None
    reference_range: str | None = None
    uncertainty_reasons: list[str] = []
    force_manual_review = False
    numeric_candidates = 0

    for cell in tail_cells:
        if _FLAG_PATTERN.fullmatch(cell):
            if flag is None:
                flag = cell.upper()
            continue

        if _UNIT_TOKEN_PATTERN.fullmatch(cell) and unit is None:
            unit = cell
            continue

        if _REFERENCE_RANGE_PATTERN.fullmatch(cell):
            if value is not None and reference_range is None:
                reference_range = _strip_ref_prefix(cell)
                continue
            if value is None and (
                unit is not None
                or '-' in cell
                or '–' in cell
                or '—' in cell
                or ' to ' in cell.lower()
                or 'less than' in cell.lower()
                or 'greater than' in cell.lower()
                or 'up to' in cell.lower()
                or 'below' in cell.lower()
                or 'above' in cell.lower()
                or 'under' in cell.lower()
            ):
                reference_range = _strip_ref_prefix(cell)
                continue

        # Handle combined or attached "value unit" cell such as "55 mg/dL" or "5%"
        attached_match = _ATTACHED_VALUE_UNIT_PATTERN.fullmatch(cell)
        if attached_match:
            if value is None:
                value = attached_match.group('value').strip()
                if unit is None:
                    unit = attached_match.group('unit').strip()
                numeric_candidates += 1
                continue

        if _VALUE_PATTERN.fullmatch(cell):
            numeric_candidates += 1
            if value is None:
                value = cell
            elif reference_range is None:
                force_manual_review = True
                uncertainty_reasons.append(
                    'Multiple numeric values appeared on the same row without a clear reference interval.'
                )
            continue

        # Preserve an unrecognized unit token (e.g., OCR-misread "7p/6") after a numeric value
        # and flag it strictly for manual review — never silently convert it.
        if value is not None and unit is None and _looks_like_unit_candidate(cell):
            unit = cell
            force_manual_review = True
            uncertainty_reasons.append(
                f'Unrecognized unit "{cell}" requires manual review.'
            )
            continue

        if _OCR_LOOKALIKE_VALUE.fullmatch(cell) and value is None:
            value = cell
            force_manual_review = True
            uncertainty_reasons.append(
                'Possible OCR character confusion detected in the result value; verify manually.'
            )
            continue

        # Handle trailing text with embedded range/flag
        if _HAS_DIGIT.search(cell) and value is not None and reference_range is None:
            parsed_ref, parsed_flag, leftover = _parse_trailing_rest(cell)
            if parsed_ref:
                reference_range = parsed_ref
            if parsed_flag and flag is None:
                flag = parsed_flag
            if leftover:
                force_manual_review = True
                uncertainty_reasons.append(
                    'Additional text on this row could not be mapped confidently.'
                )
            continue

        if _HAS_DIGIT.search(cell) and value is None:
            force_manual_review = True
            uncertainty_reasons.append(
                'Row contains numeric text that could not be matched confidently to a result value.'
            )

    if value is None:
        if not uncertainty_reasons:
            uncertainty_reasons.append('No clear numeric result value was found on this row.')
        if numeric_candidates == 0 and unit is None and reference_range is None and flag is None:
            return None
    elif unit is None:
        uncertainty_reasons.append('No supported unit was found on this row.')

    return _finalize_row(
        test_name=test_name,
        value=value,
        unit=unit,
        reference_range=reference_range,
        flag=flag,
        confidence=confidence,
        source_line=source_line,
        ocr_source=ocr_source,
        uncertainty_reasons=uncertainty_reasons,
        force_manual_review=force_manual_review,
    )


def _extract_from_inline_line(
    line: str,
    *,
    confidence: float | None,
    ocr_source: bool,
) -> StructuredLabRow | None:
    stripped = line.strip()
    if not stripped:
        return None
    match = _INLINE_LAB_PATTERN.match(stripped)
    if match is None:
        return None

    test_name = match.group('test').strip().rstrip(':=').strip()
    if _is_non_result_label(test_name):
        return None

    value = match.group('value').strip()
    rest = (match.group('rest') or '').strip()
    unit: str | None = None
    uncertainty_reasons: list[str] = []
    force_manual_review = False

    if rest:
        unit_match = _INLINE_UNIT_PREFIX_PATTERN.match(rest)
        if unit_match:
            unit = unit_match.group('unit').strip()
            rest = (unit_match.group('after') or '').strip()
        else:
            first_tok, *remaining_tokens = rest.split()
            if _looks_like_unit_candidate(first_tok):
                unit = first_tok
                rest = ' '.join(remaining_tokens).strip()
                force_manual_review = True
                uncertainty_reasons.append(
                    f'Unrecognized unit "{first_tok}" requires manual review.'
                )

    ref_range, flag, leftover = _parse_trailing_rest(rest)

    if ',' in value:
        force_manual_review = True
        uncertainty_reasons.append(
            'Ambiguous number formatting (comma) detected; verify manually.'
        )
    if leftover and _HAS_DIGIT.search(leftover):
        force_manual_review = True
        uncertainty_reasons.append(
            'Additional numeric text appeared on this line and could not be matched confidently.'
        )
    if not unit:
        uncertainty_reasons.append('No supported unit was found beside the reported value.')

    return _finalize_row(
        test_name=test_name,
        value=value,
        unit=unit,
        reference_range=ref_range,
        flag=flag,
        confidence=confidence,
        source_line=stripped,
        ocr_source=ocr_source,
        uncertainty_reasons=uncertainty_reasons,
        force_manual_review=force_manual_review,
    )


def _split_row_cells(line_text: str) -> list[str] | None:
    if '\t' in line_text:
        return [cell.strip() for cell in line_text.split('\t') if cell.strip()]
    if '|' in line_text:
        cells = [cell.strip() for cell in line_text.split('|') if cell.strip()]
        if len(cells) >= 2:
            return cells
    if _WIDE_SPACE_SPLIT.search(line_text):
        cells = [cell.strip() for cell in _WIDE_SPACE_SPLIT.split(line_text) if cell.strip()]
        if len(cells) >= 2:
            return cells
    return None


def _row_dedupe_key(row: dict[str, object]) -> tuple[str, str, str, str, str]:
    return (
        re.sub(r'\s+', ' ', str(row.get('test_name') or '').strip().casefold()),
        str(row.get('value') or '').strip().casefold(),
        str(row.get('unit') or '').strip().casefold(),
        re.sub(r'\s+', ' ', str(row.get('reference_range') or '').strip().casefold()),
        str(row.get('flag') or '').strip().casefold(),
    )


def extract_structured_lab_results(
    extracted_text: str,
    *,
    ocr_lines: tuple[OcrLine, ...] | list[OcrLine] | None = None,
    ocr_source: bool = False,
) -> list[dict[str, object]]:
    """Extract conservative structured medical table rows from text or spatial OCR lines."""
    results: list[dict[str, object]] = []
    seen_keys: set[tuple[str, str, str, str, str]] = set()

    if ocr_lines:
        items: list[tuple[str, float | None]] = [
            (line.text, line.min_confidence)
            for line in ocr_lines
            if line.text.strip()
        ]
    else:
        items = [
            (line, None)
            for line in extracted_text.splitlines()
            if line.strip()
        ]

    for line_text, confidence in items:
        if len(results) >= _MAX_STRUCTURED_ROWS:
            break

        cells = _split_row_cells(line_text)
        if cells is not None:
            row = _extract_from_table_cells(
                cells,
                source_line=line_text,
                confidence=confidence,
                ocr_source=ocr_source,
            )
        else:
            row = _extract_from_inline_line(
                line_text,
                confidence=confidence,
                ocr_source=ocr_source,
            )

        if row is not None:
            row_dict = row.to_dict()
            key = _row_dedupe_key(row_dict)
            if key not in seen_keys:
                seen_keys.add(key)
                results.append(row_dict)

    return results
