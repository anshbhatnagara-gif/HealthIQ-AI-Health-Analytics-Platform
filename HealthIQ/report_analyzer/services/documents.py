import datetime
import os
import zipfile
from decimal import Decimal

import defusedxml.ElementTree as DefusedET
import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
import openpyxl
from openpyxl.utils import get_column_letter

from report_analyzer.constants import (
    MAX_DOCX_PARAGRAPHS,
    MAX_DOCX_SIZE_BYTES,
    MAX_DOCX_TABLES,
    MAX_EXTRACTED_TEXT_CHARACTERS,
    MAX_XLSX_CELLS,
    MAX_XLSX_COLS_PER_ROW,
    MAX_XLSX_ROWS_PER_SHEET,
    MAX_XLSX_SHEETS,
    MAX_XLSX_SIZE_BYTES,
    MAX_XML_ENTRY_BYTES,
    MAX_ZIP_COMPRESSION_RATIO,
    MAX_ZIP_ENTRIES,
    MAX_ZIP_UNCOMPRESSED_BYTES,
)

from .validation import (
    InvalidReportError,
    ReportResourceLimitError,
    UnsupportedFormatError,
)

_DOCX_MAIN_CONTENT_TYPE = (
    'application/vnd.openxmlformats-officedocument.'
    'wordprocessingml.document.main+xml'
)
_XLSX_MAIN_CONTENT_TYPE = (
    'application/vnd.openxmlformats-officedocument.'
    'spreadsheetml.sheet.main+xml'
)
_MACRO_CONTENT_TYPE_MARKERS = (
    'macroenabled',
    'vbaproject',
)


def _read_bounded_zip_entry(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    max_entry_bytes: int,
    remaining_budget: int,
) -> bytes:
    chunks: list[bytes] = []
    total_read = 0
    allowed = min(max_entry_bytes, remaining_budget)
    with archive.open(info, 'r') as entry_stream:
        while True:
            chunk = entry_stream.read(65536)
            if not chunk:
                break
            total_read += len(chunk)
            if total_read > allowed:
                raise ReportResourceLimitError(
                    'The uploaded document exceeds safe uncompressed size limits.'
                )
            chunks.append(chunk)
    return b''.join(chunks)


def _check_zip_safety(archive: zipfile.ZipFile) -> tuple[list[zipfile.ZipInfo], int]:
    entries = archive.infolist()
    if not entries:
        raise InvalidReportError('The uploaded document archive is empty.')
    if len(entries) > MAX_ZIP_ENTRIES:
        raise ReportResourceLimitError(
            f'The document archive exceeds the {MAX_ZIP_ENTRIES}-entry safety limit.'
        )

    declared_total = 0
    for info in entries:
        if info.flag_bits & 0x1:
            raise UnsupportedFormatError(
                'Password-protected or encrypted documents are not supported.'
            )
        filename_lower = info.filename.lower()
        if filename_lower.endswith('vbaproject.bin') or 'vbaproject' in filename_lower:
            raise UnsupportedFormatError(
                'Macro-enabled documents are not supported.'
            )
        if info.file_size < 0 or info.compress_size < 0:
            raise InvalidReportError('The document archive contains invalid entry sizes.')
        declared_total += info.file_size
        if declared_total > MAX_ZIP_UNCOMPRESSED_BYTES:
            raise ReportResourceLimitError(
                'The document uncompressed size exceeds safe processing limits.'
            )
        if info.file_size > 4096:
            if info.compress_size == 0 or (
                info.file_size / info.compress_size
            ) > MAX_ZIP_COMPRESSION_RATIO:
                raise ReportResourceLimitError(
                    'The document compression ratio exceeds safe limits.'
                )
    return entries, declared_total


def _inspect_content_types(content_types_xml: bytes) -> str:
    try:
        root = DefusedET.fromstring(content_types_xml)
    except Exception as error:
        raise InvalidReportError(
            'The document contains malformed XML metadata.'
        ) from error

    found_types: list[str] = []
    for elem in root.iter():
        content_type = (elem.attrib.get('ContentType') or '').strip()
        lowered = content_type.lower()
        if any(marker in lowered for marker in _MACRO_CONTENT_TYPE_MARKERS):
            raise UnsupportedFormatError(
                'Macro-enabled Office files (.docm, .xlsm) are not supported.'
            )
        if content_type:
            found_types.append(content_type)

    if _DOCX_MAIN_CONTENT_TYPE in found_types:
        return 'docx'
    if _XLSX_MAIN_CONTENT_TYPE in found_types:
        return 'xlsx'
    raise UnsupportedFormatError(
        'The uploaded ZIP archive is not a supported DOCX or XLSX file.'
    )


def inspect_ooxml_zip_format(path: str | os.PathLike) -> str:
    """Safely inspect an OOXML ZIP container and return 'docx' or 'xlsx'."""
    try:
        with zipfile.ZipFile(os.fspath(path), 'r') as archive:
            entries, _ = _check_zip_safety(archive)
            by_name = {info.filename: info for info in entries}
            content_types_info = by_name.get('[Content_Types].xml')
            if content_types_info is None:
                raise UnsupportedFormatError(
                    'The uploaded ZIP archive is not a valid DOCX or XLSX document.'
                )
            content_types_bytes = _read_bounded_zip_entry(
                archive,
                content_types_info,
                max_entry_bytes=MAX_XML_ENTRY_BYTES,
                remaining_budget=MAX_ZIP_UNCOMPRESSED_BYTES,
            )
            detected = _inspect_content_types(content_types_bytes)
            if detected == 'docx' and 'word/document.xml' not in by_name:
                raise InvalidReportError('The DOCX file is missing word/document.xml.')
            if detected == 'xlsx' and 'xl/workbook.xml' not in by_name:
                raise InvalidReportError('The XLSX file is missing xl/workbook.xml.')
            return detected
    except (UnsupportedFormatError, ReportResourceLimitError, InvalidReportError):
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError) as error:
        raise InvalidReportError(
            'The uploaded Office document is malformed or cannot be opened.'
        ) from error


def validate_ooxml_file(
    path: str | os.PathLike,
    *,
    expected_format: str,
) -> None:
    """Validate size, ZIP bomb guards, defused XML parsing, and library readability."""
    file_path = os.fspath(path)
    size_bytes = os.path.getsize(file_path)
    max_bytes = MAX_DOCX_SIZE_BYTES if expected_format == 'docx' else MAX_XLSX_SIZE_BYTES
    if size_bytes == 0:
        raise InvalidReportError('The uploaded document is empty.')
    if size_bytes > max_bytes:
        raise ReportResourceLimitError(
            f'{expected_format.upper()} reports must be 25 MB or smaller.'
        )

    detected = inspect_ooxml_zip_format(file_path)
    if detected != expected_format:
        raise UnsupportedFormatError(
            'The document contents do not match the uploaded file extension.'
        )

    try:
        with zipfile.ZipFile(file_path, 'r') as archive:
            entries, _ = _check_zip_safety(archive)
            remaining_budget = MAX_ZIP_UNCOMPRESSED_BYTES
            for info in entries:
                if info.is_dir():
                    continue
                is_xml = info.filename.lower().endswith(('.xml', '.rels'))
                entry_limit = MAX_XML_ENTRY_BYTES if is_xml else remaining_budget
                payload = _read_bounded_zip_entry(
                    archive,
                    info,
                    max_entry_bytes=entry_limit,
                    remaining_budget=remaining_budget,
                )
                remaining_budget -= len(payload)
                if is_xml:
                    try:
                        DefusedET.fromstring(payload)
                    except Exception as error:
                        raise InvalidReportError(
                            'The document contains unsafe or malformed XML.'
                        ) from error
    except (UnsupportedFormatError, ReportResourceLimitError, InvalidReportError):
        raise
    except (zipfile.BadZipFile, zipfile.LargeZipFile, OSError, ValueError) as error:
        raise InvalidReportError(
            'The uploaded Office document is malformed or cannot be opened.'
        ) from error

    if expected_format == 'docx':
        try:
            with open(file_path, 'rb') as doc_stream:
                docx.Document(doc_stream)
        except Exception as error:
            raise InvalidReportError(
                'The DOCX document is malformed or cannot be opened.'
            ) from error
    else:
        workbook = None
        try:
            with open(file_path, 'rb') as wb_stream:
                workbook = openpyxl.load_workbook(
                    wb_stream,
                    read_only=True,
                    data_only=True,
                )
                if len(workbook.sheetnames) > MAX_XLSX_SHEETS:
                    raise ReportResourceLimitError(
                        f'XLSX workbooks must contain {MAX_XLSX_SHEETS} sheets or fewer.'
                    )
        except ReportResourceLimitError:
            raise
        except Exception as error:
            raise InvalidReportError(
                'The XLSX workbook is malformed or cannot be opened.'
            ) from error
        finally:
            if workbook is not None:
                workbook.close()


def _clean_inline_text(value: str) -> str:
    return ' '.join(value.replace('\x00', '').splitlines()).strip()


def _append_bounded_line(
    lines: list[str],
    total_chars: int,
    line: str,
) -> int:
    if not line:
        return total_chars
    additional = len(line) + (1 if lines else 0)
    if total_chars + additional > MAX_EXTRACTED_TEXT_CHARACTERS:
        raise ReportResourceLimitError(
            'Extracted text exceeds the '
            f'{MAX_EXTRACTED_TEXT_CHARACTERS:,}-character processing limit. '
            'The text was not truncated.'
        )
    lines.append(line)
    return total_chars + additional


def extract_docx_text(path: str | os.PathLike) -> str:
    """Extract paragraph and table text from a validated DOCX file."""
    text, _ = extract_docx_content(path)
    return text


def extract_docx_content(
    path: str | os.PathLike,
) -> tuple[str, dict[str, dict[str, object] | list[dict[str, object]]]]:
    """Extract DOCX text with paragraph/table/row/column provenance."""
    file_path = os.fspath(path)
    validate_ooxml_file(file_path, expected_format='docx')

    try:
        with open(file_path, 'rb') as doc_stream:
            document = docx.Document(doc_stream)
    except Exception as error:
        raise InvalidReportError(
            'The DOCX document is malformed or cannot be opened.'
        ) from error

    lines: list[str] = []
    provenance_by_line: dict[str, dict[str, object] | list[dict[str, object]]] = {}
    total_chars = 0
    paragraph_count = 0
    table_count = 0

    for child in document.element.body:
        tag = child.tag.rsplit('}', 1)[-1]
        if tag == 'p':
            paragraph_count += 1
            if paragraph_count > MAX_DOCX_PARAGRAPHS:
                raise ReportResourceLimitError(
                    f'DOCX documents must contain {MAX_DOCX_PARAGRAPHS:,} paragraphs or fewer.'
                )
            text = _clean_inline_text(Paragraph(child, document).text)
            total_chars = _append_bounded_line(lines, total_chars, text)
            if text:
                paragraph_provenance = {
                    'status': 'Available',
                    'source': f'DOCX paragraph {paragraph_count}',
                    'format': 'docx',
                    'paragraph_index': paragraph_count,
                }
                existing = provenance_by_line.get(text)
                if isinstance(existing, list):
                    existing.append(paragraph_provenance)
                elif isinstance(existing, dict):
                    provenance_by_line[text] = [existing, paragraph_provenance]
                else:
                    provenance_by_line[text] = paragraph_provenance
        elif tag == 'tbl':
            table_count += 1
            if table_count > MAX_DOCX_TABLES:
                raise ReportResourceLimitError(
                    f'DOCX documents must contain {MAX_DOCX_TABLES:,} tables or fewer.'
                )
            table = Table(child, document)
            for row_index, row in enumerate(table.rows, start=1):
                seen_cells: set[int] = set()
                row_values: list[str] = []
                column_indexes: list[int] = []
                for column_index, cell in enumerate(row.cells, start=1):
                    cell_id = id(cell._tc)
                    if cell_id in seen_cells:
                        continue
                    seen_cells.add(cell_id)
                    cell_text = _clean_inline_text(cell.text)
                    if cell_text:
                        row_values.append(cell_text)
                        column_indexes.append(column_index)
                if row_values:
                    # Use tabs (not pipes) so Phase 6.3 matches term-value pairs on the same line.
                    line = '\t'.join(row_values)
                    total_chars = _append_bounded_line(
                        lines,
                        total_chars,
                        line,
                    )
                    table_provenance = {
                        'status': 'Available',
                        'source': f'DOCX table {table_count}, row {row_index}',
                        'format': 'docx',
                        'table_index': table_count,
                        'row_index': row_index,
                        'column_indexes': column_indexes,
                        'columns': list(
                            f'C{column_index}' for column_index in column_indexes
                        ),
                    }
                    existing = provenance_by_line.get(line)
                    if isinstance(existing, list):
                        existing.append(table_provenance)
                    elif isinstance(existing, dict):
                        provenance_by_line[line] = [existing, table_provenance]
                    else:
                        provenance_by_line[line] = table_provenance

    extracted = '\n'.join(lines)
    if not extracted:
        raise InvalidReportError(
            'This DOCX document does not contain any readable text.'
        )
    return extracted, provenance_by_line


def _format_cell_value(value: object) -> str:
    if value is None:
        return ''
    if isinstance(value, bool):
        return 'TRUE' if value else 'FALSE'
    if isinstance(value, (int, float, Decimal)):
        return str(value)
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    return _clean_inline_text(str(value))


def extract_xlsx_text(path: str | os.PathLike) -> str:
    """Extract cached cell values from a validated XLSX workbook in read-only mode."""
    text, _ = extract_xlsx_content(path)
    return text


def extract_xlsx_content(
    path: str | os.PathLike,
) -> tuple[str, dict[str, dict[str, object] | list[dict[str, object]]]]:
    """Extract XLSX text with worksheet, row and cell provenance."""
    file_path = os.fspath(path)
    validate_ooxml_file(file_path, expected_format='xlsx')

    with open(file_path, 'rb') as wb_stream:
        workbook = openpyxl.load_workbook(
            wb_stream,
            read_only=True,
            data_only=True,
        )
        try:
            if len(workbook.sheetnames) > MAX_XLSX_SHEETS:
                raise ReportResourceLimitError(
                    f'XLSX workbooks must contain {MAX_XLSX_SHEETS} sheets or fewer.'
                )

            lines: list[str] = []
            provenance_by_line: dict[
                str,
                dict[str, object] | list[dict[str, object]],
            ] = {}
            total_chars = 0
            total_cells = 0

            for sheet_name in workbook.sheetnames:
                worksheet = workbook[sheet_name]
                sheet_lines: list[str] = []
                sheet_chars = total_chars

                for row_index, row in enumerate(
                    worksheet.iter_rows(values_only=True),
                    start=1,
                ):
                    if row_index > MAX_XLSX_ROWS_PER_SHEET:
                        raise ReportResourceLimitError(
                            f'XLSX sheets must contain {MAX_XLSX_ROWS_PER_SHEET:,} rows or fewer.'
                        )
                    if len(row) > MAX_XLSX_COLS_PER_ROW:
                        raise ReportResourceLimitError(
                            f'XLSX rows must contain {MAX_XLSX_COLS_PER_ROW} columns or fewer.'
                        )
                    total_cells += len(row)
                    if total_cells > MAX_XLSX_CELLS:
                        raise ReportResourceLimitError(
                            f'XLSX workbooks must contain {MAX_XLSX_CELLS:,} cells or fewer.'
                        )

                    formatted_cells = [
                        cell_text
                        for value in row
                        if (cell_text := _format_cell_value(value))
                    ]
                    if formatted_cells:
                        # Use tabs (not pipes) so Phase 6.3 matches term-value pairs on the same line.
                        line = '\t'.join(formatted_cells)
                        sheet_chars = _append_bounded_line(
                            sheet_lines,
                            sheet_chars,
                            line,
                        )
                        nonempty_columns = [
                            index for index, value in enumerate(row, start=1)
                            if _format_cell_value(value)
                        ]
                        cell_references = [
                            f'{get_column_letter(column)}{row_index}'
                            for column in nonempty_columns
                        ]
                        sheet_provenance = {
                            'status': 'Available',
                            'source': f'XLSX sheet {sheet_name}, row {row_index}',
                            'format': 'xlsx',
                            'worksheet': sheet_name,
                            'row_index': row_index,
                            'cell_references': cell_references,
                        }
                        existing = provenance_by_line.get(line)
                        if isinstance(existing, list):
                            existing.append(sheet_provenance)
                        elif isinstance(existing, dict):
                            provenance_by_line[line] = [existing, sheet_provenance]
                        else:
                            provenance_by_line[line] = sheet_provenance

                if sheet_lines:
                    header_line = f'Sheet: {_clean_inline_text(sheet_name)}'
                    total_chars = _append_bounded_line(lines, total_chars, header_line)
                    for row_line in sheet_lines:
                        total_chars = _append_bounded_line(lines, total_chars, row_line)

            extracted = '\n'.join(lines)
            if not extracted:
                raise InvalidReportError(
                    'This XLSX workbook does not contain any readable text or cached cell values.'
                )
            return extracted, provenance_by_line
        finally:
            workbook.close()
