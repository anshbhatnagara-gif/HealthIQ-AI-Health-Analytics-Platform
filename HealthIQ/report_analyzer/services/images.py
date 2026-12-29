from dataclasses import dataclass
import os
import warnings
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from report_analyzer.constants import (
    MAX_EXTRACTED_TEXT_CHARACTERS,
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_IMAGE_WIDTH,
    MIN_IMAGE_DIMENSION,
    OCR_PAGE_TIMEOUT_SECONDS,
)

from .ocr import OcrEmptyResultError, OcrLine, ocr_pil_image_with_metadata
from .validation import (
    InvalidReportError,
    ReportResourceLimitError,
    UnsupportedFormatError,
)

_PILLOW_FORMAT_TO_CODE = {
    'JPEG': 'jpg',
    'PNG': 'png',
    'WEBP': 'webp',
}

_OCR_IMAGE_WARNING = (
    'Local OCR (RapidOCR) was used to read this image. OCR may misread digits, '
    'decimals, or units; verify values against your original file.'
)
_OCR_LOW_CONFIDENCE_WARNING = (
    'Local OCR (RapidOCR) detected low-confidence text in this image. '
    'OCR may misread digits, decimals, or units; manual review is required.'
)


def _check_image_dimensions(width: int, height: int) -> None:
    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        raise InvalidReportError(
            f'Images must be at least {MIN_IMAGE_DIMENSION} x {MIN_IMAGE_DIMENSION} pixels.'
        )
    if (
        width > MAX_IMAGE_WIDTH
        or height > MAX_IMAGE_HEIGHT
        or width * height > MAX_IMAGE_PIXELS
    ):
        raise ReportResourceLimitError(
            f'Image dimensions must not exceed {MAX_IMAGE_WIDTH} x {MAX_IMAGE_HEIGHT} pixels '
            f'({MAX_IMAGE_PIXELS:,} pixels total).'
        )


def validate_image_file(
    path: str | os.PathLike,
    *,
    expected_format: str | None = None,
) -> tuple[str, int, int]:
    """Verify image structure, format, frame count, and pixel/dimension bounds."""
    file_path = Path(os.fspath(path))
    size_bytes = file_path.stat().st_size
    if size_bytes == 0:
        raise InvalidReportError('The uploaded image is empty.')
    if size_bytes > MAX_IMAGE_SIZE_BYTES:
        raise ReportResourceLimitError('Image reports must be 20 MB or smaller.')

    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(file_path) as image:
                image.verify()

            with Image.open(file_path) as image:
                detected_code = _PILLOW_FORMAT_TO_CODE.get(image.format or '')
                if detected_code is None:
                    raise UnsupportedFormatError(
                        'Only JPG/JPEG, PNG, and WEBP images are supported.'
                    )
                if expected_format and detected_code != expected_format:
                    raise UnsupportedFormatError(
                        'The image format does not match the uploaded file extension.'
                    )
                if getattr(image, 'is_animated', False) or getattr(image, 'n_frames', 1) > 1:
                    raise UnsupportedFormatError(
                        'Animated or multi-frame images are not supported.'
                    )
                width, height = image.size
                _check_image_dimensions(width, height)
                image.load()
                return detected_code, width, height
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ReportResourceLimitError(
            'Image dimensions exceed safe pixel limits.'
        ) from error
    except (UnsupportedFormatError, ReportResourceLimitError, InvalidReportError):
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as error:
        raise InvalidReportError(
            'The uploaded image is malformed or cannot be decoded.'
        ) from error
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit


def prepare_image_for_ocr(image: Image.Image) -> Image.Image:
    """Normalize EXIF orientation, flatten alpha on white, and drop metadata."""
    transposed = ImageOps.exif_transpose(image)
    width, height = transposed.size
    _check_image_dimensions(width, height)

    has_alpha = transposed.mode in ('RGBA', 'LA') or (
        transposed.mode == 'P' and 'transparency' in transposed.info
    )
    if has_alpha:
        rgba = transposed.convert('RGBA')
        background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba).convert('RGB')
        return composited.copy()

    if transposed.mode not in ('RGB', 'L'):
        return transposed.convert('RGB').copy()

    return transposed.copy()


@dataclass(frozen=True, slots=True)
class ImageExtractionResult:
    text: str
    page_count: int
    ocr_warning: str
    raw_ocr_text: str
    ocr_lines: tuple[OcrLine, ...]


def extract_image_content(
    path: str | os.PathLike,
    *,
    expected_format: str | None = None,
) -> ImageExtractionResult:
    """Validate an image, normalize orientation/alpha, and extract text + OCR boxes."""
    validate_image_file(path, expected_format=expected_format)
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(os.fspath(path)) as raw_image:
            prepared = prepare_image_for_ocr(raw_image)
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ReportResourceLimitError(
            'Image dimensions exceed safe pixel limits.'
        ) from error
    except (UnsupportedFormatError, ReportResourceLimitError, InvalidReportError):
        raise
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise InvalidReportError(
            'The uploaded image is malformed or cannot be decoded.'
        ) from error
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit

    try:
        ocr_result = ocr_pil_image_with_metadata(
            prepared,
            timeout_seconds=OCR_PAGE_TIMEOUT_SECONDS,
        )
    finally:
        prepared.close()

    extracted_text = ocr_result.text
    if len(extracted_text) > MAX_EXTRACTED_TEXT_CHARACTERS:
        raise ReportResourceLimitError(
            'Extracted text exceeds the '
            f'{MAX_EXTRACTED_TEXT_CHARACTERS:,}-character processing limit. '
            'The text was not truncated.'
        )
    if not extracted_text:
        raise OcrEmptyResultError(
            'No readable text could be extracted from this image via local OCR.'
        )
    sourced_lines = tuple(
        OcrLine(
            text=line.text,
            tokens=line.tokens,
            min_confidence=line.min_confidence,
            avg_confidence=line.avg_confidence,
            low_confidence=line.low_confidence,
            page_number=1,
            source_identifier='Image 1',
        )
        for line in ocr_result.lines
    )
    warning = (
        _OCR_LOW_CONFIDENCE_WARNING
        if ocr_result.low_confidence
        else _OCR_IMAGE_WARNING
    )
    return ImageExtractionResult(
        text=extracted_text,
        page_count=1,
        ocr_warning=warning,
        raw_ocr_text=ocr_result.raw_text,
        ocr_lines=sourced_lines,
    )


def extract_image_text(
    path: str | os.PathLike,
    *,
    expected_format: str | None = None,
) -> tuple[str, int, str]:
    """Validate an image, normalize orientation/alpha, and extract text via local OCR."""
    result = extract_image_content(path, expected_format=expected_format)
    return result.text, result.page_count, result.ocr_warning
