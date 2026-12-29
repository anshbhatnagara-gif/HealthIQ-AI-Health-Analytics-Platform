from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
import statistics
import threading

import numpy as np
from PIL import Image

from report_analyzer.constants import (
    MAX_IMAGE_HEIGHT,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_WIDTH,
    OCR_PAGE_TIMEOUT_SECONDS,
)

from .validation import ReportProcessingError, ReportResourceLimitError

LOW_OCR_CONFIDENCE_THRESHOLD = 0.80
_MODEL_FILENAMES = {
    'det': 'PP-OCRv6_det_small.onnx',
    'cls': 'ch_ppocr_mobile_v2.0_cls_mobile.onnx',
    'rec': 'PP-OCRv6_rec_small.onnx',
}

_ENGINE_LOCK = threading.Lock()
_CACHED_ENGINE = None


class OcrError(ReportProcessingError):
    """Base error for local OCR processing failures."""


class OcrUnavailableError(OcrError):
    """Raised when RapidOCR, ONNX Runtime, or bundled local ONNX models are unavailable."""


class OcrTimeoutError(OcrError):
    """Raised when local OCR exceeds the configured wall-clock timeout."""


class OcrEmptyResultError(OcrError):
    """Raised when local OCR completes but yields no readable text."""


@dataclass(frozen=True, slots=True)
class OcrToken:
    text: str
    score: float | None
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def x_center(self) -> float:
        return (self.x_min + self.x_max) / 2.0

    @property
    def y_center(self) -> float:
        return (self.y_min + self.y_max) / 2.0

    @property
    def height(self) -> float:
        return max(self.y_max - self.y_min, 1.0)


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    tokens: tuple[OcrToken, ...]
    min_confidence: float | None
    avg_confidence: float | None
    low_confidence: bool
    page_number: int | None = None
    source_identifier: str | None = None


@dataclass(frozen=True, slots=True)
class OcrResult:
    text: str
    line_count: int
    min_confidence: float | None
    avg_confidence: float | None
    low_confidence: bool
    raw_text: str = ''
    tokens: tuple[OcrToken, ...] = ()
    lines: tuple[OcrLine, ...] = ()


def get_local_ocr_model_paths() -> dict[str, Path] | None:
    """Locate bundled RapidOCR ONNX model files without downloading anything."""
    try:
        import onnxruntime  # noqa: F401
        import rapidocr
    except ImportError:
        return None

    models_dir = Path(rapidocr.__file__).resolve().parent / 'models'
    resolved: dict[str, Path] = {}
    for key, filename in _MODEL_FILENAMES.items():
        model_path = models_dir / filename
        if not model_path.is_file():
            return None
        resolved[key] = model_path
    return resolved


def is_ocr_available() -> bool:
    """Return whether local RapidOCR + ONNX Runtime and all bundled models exist."""
    return get_local_ocr_model_paths() is not None


def _get_rapidocr_engine():
    """Return a thread-safe singleton RapidOCR engine configured for local ONNX models."""
    global _CACHED_ENGINE
    if _CACHED_ENGINE is not None:
        return _CACHED_ENGINE

    with _ENGINE_LOCK:
        if _CACHED_ENGINE is not None:
            return _CACHED_ENGINE

        model_paths = get_local_ocr_model_paths()
        if model_paths is None:
            raise OcrUnavailableError(
                'Local OCR is unavailable because RapidOCR, ONNX Runtime, or bundled OCR models are missing.'
            )

        try:
            from rapidocr import EngineType, RapidOCR
        except ImportError as error:
            raise OcrUnavailableError(
                'Local OCR is unavailable because RapidOCR is not installed.'
            ) from error

        params = {
            'Global.log_level': 'error',
            'Det.engine_type': EngineType.ONNXRUNTIME,
            'Cls.engine_type': EngineType.ONNXRUNTIME,
            'Rec.engine_type': EngineType.ONNXRUNTIME,
            'Det.model_path': str(model_paths['det']),
            'Cls.model_path': str(model_paths['cls']),
            'Rec.model_path': str(model_paths['rec']),
        }
        try:
            _CACHED_ENGINE = RapidOCR(params=params)
        except Exception as error:
            raise OcrUnavailableError(
                'Local OCR engine could not be initialized from bundled offline models.'
            ) from error
        return _CACHED_ENGINE


def _run_engine(image_array: np.ndarray):
    engine = _get_rapidocr_engine()
    return engine(image_array)


def _normalize_box(raw_box) -> tuple[float, float, float, float] | None:
    try:
        points = list(raw_box)
        if not points:
            return None
        xs = [float(pt[0]) for pt in points]
        ys = [float(pt[1]) for pt in points]
        return min(xs), min(ys), max(xs), max(ys)
    except (TypeError, ValueError, IndexError):
        return None


def _build_line_from_tokens(row_tokens: list[OcrToken]) -> OcrLine:
    sorted_tokens = sorted(row_tokens, key=lambda tok: (tok.x_min, tok.y_center))
    heights = [tok.height for tok in sorted_tokens]
    median_height = statistics.median(heights) if heights else 16.0
    col_gap_threshold = max(12.0, 1.2 * median_height)

    parts: list[str] = [sorted_tokens[0].text]
    for prev_tok, curr_tok in zip(sorted_tokens, sorted_tokens[1:]):
        gap = curr_tok.x_min - prev_tok.x_max
        separator = '\t' if gap >= col_gap_threshold else ' '
        parts.append(separator)
        parts.append(curr_tok.text)

    scores = [tok.score for tok in sorted_tokens if tok.score is not None]
    min_conf = min(scores) if scores else None
    avg_conf = (sum(scores) / len(scores)) if scores else None
    low_conf = bool(
        (min_conf is not None and min_conf < LOW_OCR_CONFIDENCE_THRESHOLD)
        or (avg_conf is not None and avg_conf < LOW_OCR_CONFIDENCE_THRESHOLD)
    )
    return OcrLine(
        text=''.join(parts).strip(),
        tokens=tuple(sorted_tokens),
        min_confidence=min_conf,
        avg_confidence=avg_conf,
        low_confidence=low_conf,
    )


def reconstruct_rows_from_tokens(tokens: list[OcrToken]) -> tuple[OcrLine, ...]:
    """Group spatially aligned OCR tokens into top-to-bottom, left-to-right table rows."""
    if not tokens:
        return ()

    sorted_by_y = sorted(tokens, key=lambda tok: (tok.y_center, tok.x_min))
    rows: list[list[OcrToken]] = []

    for token in sorted_by_y:
        best_row_idx: int | None = None
        best_distance: float | None = None
        for row_idx, row in enumerate(rows):
            row_y = statistics.median(item.y_center for item in row)
            row_h = statistics.median(item.height for item in row)
            avg_h = 0.5 * (token.height + row_h)
            tolerance = max(6.0, 0.65 * avg_h)
            distance = abs(token.y_center - row_y)
            if distance <= tolerance and (best_distance is None or distance < best_distance):
                best_distance = distance
                best_row_idx = row_idx

        if best_row_idx is None:
            rows.append([token])
        else:
            rows[best_row_idx].append(token)

    rows.sort(key=lambda row: statistics.median(item.y_center for item in row))
    return tuple(_build_line_from_tokens(row) for row in rows)


def _extract_ocr_result(output) -> OcrResult:
    raw_texts = getattr(output, 'txts', None)
    raw_scores = getattr(output, 'scores', None)
    raw_boxes = getattr(output, 'boxes', None)
    if not raw_texts:
        return OcrResult(
            text='',
            line_count=0,
            min_confidence=None,
            avg_confidence=None,
            low_confidence=False,
            raw_text='',
            tokens=(),
            lines=(),
        )

    cleaned_raw_lines: list[str] = []
    scores: list[float] = []
    tokens: list[OcrToken] = []
    has_all_boxes = raw_boxes is not None and len(raw_boxes) == len(raw_texts)

    for index, line in enumerate(raw_texts):
        cleaned = str(line).replace('\x00', '').strip()
        if not cleaned:
            continue
        cleaned_raw_lines.append(cleaned)
        score: float | None = None
        if raw_scores is not None and index < len(raw_scores):
            try:
                score = float(raw_scores[index])
                scores.append(score)
            except (TypeError, ValueError):
                score = None

        if has_all_boxes:
            bounds = _normalize_box(raw_boxes[index])
            if bounds is not None:
                tokens.append(
                    OcrToken(
                        text=cleaned,
                        score=score,
                        x_min=bounds[0],
                        y_min=bounds[1],
                        x_max=bounds[2],
                        y_max=bounds[3],
                    )
                )

    raw_text = '\n'.join(cleaned_raw_lines)
    if not raw_text:
        return OcrResult(
            text='',
            line_count=0,
            min_confidence=None,
            avg_confidence=None,
            low_confidence=False,
            raw_text='',
            tokens=(),
            lines=(),
        )

    if tokens and len(tokens) == len(cleaned_raw_lines):
        reconstructed_lines = reconstruct_rows_from_tokens(tokens)
        text = '\n'.join(line.text for line in reconstructed_lines if line.text)
    else:
        reconstructed_lines = ()
        text = raw_text

    min_conf = min(scores) if scores else None
    avg_conf = (sum(scores) / len(scores)) if scores else None
    low_conf = bool(
        (min_conf is not None and min_conf < LOW_OCR_CONFIDENCE_THRESHOLD)
        or (avg_conf is not None and avg_conf < LOW_OCR_CONFIDENCE_THRESHOLD)
    )
    return OcrResult(
        text=text,
        line_count=len(reconstructed_lines) if reconstructed_lines else len(cleaned_raw_lines),
        min_confidence=min_conf,
        avg_confidence=avg_conf,
        low_confidence=low_conf,
        raw_text=raw_text,
        tokens=tuple(tokens),
        lines=reconstructed_lines,
    )


def ocr_pil_image_with_metadata(
    image: Image.Image,
    *,
    timeout_seconds: int = OCR_PAGE_TIMEOUT_SECONDS,
) -> OcrResult:
    """Run offline RapidOCR + ONNX Runtime on an already-validated PIL Image."""
    width, height = image.size
    if (
        width > MAX_IMAGE_WIDTH
        or height > MAX_IMAGE_HEIGHT
        or width * height > MAX_IMAGE_PIXELS
    ):
        raise ReportResourceLimitError(
            'Image dimensions exceed safe OCR processing limits.'
        )

    if not is_ocr_available():
        raise OcrUnavailableError(
            'Local OCR is unavailable because RapidOCR, ONNX Runtime, or bundled OCR models are missing.'
        )

    rgb_image = image if image.mode == 'RGB' else image.convert('RGB')
    image_array = np.asarray(rgb_image)
    effective_timeout = max(1, int(timeout_seconds))

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_run_engine, image_array)
    try:
        output = future.result(timeout=effective_timeout)
    except OcrError:
        raise
    except (FuturesTimeoutError, TimeoutError) as error:
        future.cancel()
        raise OcrTimeoutError(
            'Local OCR timed out before completing text extraction.'
        ) from error
    except RuntimeError as error:
        if 'timeout' in str(error).lower():
            raise OcrTimeoutError(
                'Local OCR timed out before completing text extraction.'
            ) from error
        raise OcrError(
            'Local OCR could not extract text from this file.'
        ) from error
    except (OSError, ValueError) as error:
        raise OcrError(
            'Local OCR could not extract text from this file.'
        ) from error
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    return _extract_ocr_result(output)


def ocr_pil_image(
    image: Image.Image,
    *,
    timeout_seconds: int = OCR_PAGE_TIMEOUT_SECONDS,
) -> str:
    """Run offline RapidOCR + ONNX Runtime and return extracted text only."""
    return ocr_pil_image_with_metadata(
        image,
        timeout_seconds=timeout_seconds,
    ).text
