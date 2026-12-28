import numpy as np
import pandas as pd
from django.core.exceptions import ValidationError

from health_records.models import HealthRecord

from .records import DATAFRAME_COLUMNS


_VALID_UNITS = {
    HealthRecord.RecordType.BLOOD_PRESSURE: {HealthRecord.Unit.MMHG},
    HealthRecord.RecordType.HEART_RATE: {HealthRecord.Unit.BPM},
    HealthRecord.RecordType.BLOOD_GLUCOSE: {HealthRecord.Unit.MG_DL},
    HealthRecord.RecordType.BODY_TEMPERATURE: {
        HealthRecord.Unit.CELSIUS,
        HealthRecord.Unit.FAHRENHEIT,
    },
}


def _finite_values(values):
    numeric = pd.to_numeric(values, errors='coerce').to_numpy(dtype=float)
    return numeric[np.isfinite(numeric)]


def _finite_float(value) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def compute_series_statistics(values: np.ndarray) -> dict[str, int | float | None]:
    """Compute descriptive location, percentile, and spread statistics for finite values."""
    numeric = np.asarray(values, dtype=float)
    finite = numeric[np.isfinite(numeric)]
    count = int(finite.size)
    if count == 0:
        return {
            'count': 0,
            'mean': None,
            'median': None,
            'min': None,
            'max': None,
            'range': None,
            'p25': None,
            'p75': None,
            'p90': None,
            'iqr': None,
            'std': None,
            'variance': None,
            'coefficient_of_variation': None,
        }

    mean_val = _finite_float(np.mean(finite))
    median_val = _finite_float(np.median(finite))
    min_val = _finite_float(np.min(finite))
    max_val = _finite_float(np.max(finite))
    range_val = (
        _finite_float(max_val - min_val)
        if min_val is not None and max_val is not None
        else None
    )
    p25_raw, p75_raw, p90_raw = np.percentile(finite, [25, 75, 90])
    p25_val = _finite_float(p25_raw)
    p75_val = _finite_float(p75_raw)
    p90_val = _finite_float(p90_raw)
    iqr_val = (
        _finite_float(p75_val - p25_val)
        if p75_val is not None and p25_val is not None
        else None
    )

    if count >= 2:
        std_val = _finite_float(np.std(finite, ddof=1))
        var_val = _finite_float(np.var(finite, ddof=1))
        cov_val = (
            _finite_float((std_val / abs(mean_val)) * 100.0)
            if std_val is not None and mean_val is not None and mean_val != 0.0
            else None
        )
    else:
        std_val = None
        var_val = None
        cov_val = None

    return {
        'count': count,
        'mean': mean_val,
        'median': median_val,
        'min': min_val,
        'max': max_val,
        'range': range_val,
        'p25': p25_val,
        'p75': p75_val,
        'p90': p90_val,
        'iqr': iqr_val,
        'std': std_val,
        'variance': var_val,
        'coefficient_of_variation': cov_val,
    }


def _statistics(values):
    return compute_series_statistics(values)


def _component_statistics(values, suffix: str) -> dict[str, float | None]:
    stats = compute_series_statistics(values)
    return {
        f'{key}_{suffix}': stats[key]
        for key in (
            'mean',
            'median',
            'min',
            'max',
            'range',
            'p25',
            'p75',
            'p90',
            'iqr',
            'std',
            'variance',
            'coefficient_of_variation',
        )
    }


def build_descriptive_summary(dataframe):
    """Summarize measurements by type and unit; this is descriptive, not medical advice."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError('Expected a Pandas DataFrame.')
    if dataframe.empty:
        return []

    missing_columns = set(DATAFRAME_COLUMNS) - set(dataframe.columns)
    if missing_columns:
        missing = ', '.join(sorted(missing_columns))
        raise ValidationError(f'The analytics data is missing required columns: {missing}.')

    summaries = []
    usable = dataframe.dropna(subset=['record_type', 'unit'])
    for record_type, units in _VALID_UNITS.items():
        for unit in sorted(units):
            group = usable.loc[
                (usable['record_type'] == record_type)
                & (usable['unit'] == unit)
            ]
            if group.empty:
                continue

            if record_type == HealthRecord.RecordType.BLOOD_PRESSURE:
                systolic = pd.to_numeric(group['systolic'], errors='coerce').to_numpy(
                    dtype=float
                )
                diastolic = pd.to_numeric(group['diastolic'], errors='coerce').to_numpy(
                    dtype=float
                )
                valid = (
                    np.isfinite(systolic)
                    & np.isfinite(diastolic)
                    & (diastolic > 0)
                    & (systolic > diastolic)
                )
                if not valid.any():
                    continue
                summary = {
                    'record_type': record_type,
                    'unit': unit,
                    'count': int(valid.sum()),
                    **_component_statistics(systolic[valid], 'systolic'),
                    **_component_statistics(diastolic[valid], 'diastolic'),
                }
            else:
                values = _finite_values(group['measurement_value'])
                if record_type in {
                    HealthRecord.RecordType.HEART_RATE,
                    HealthRecord.RecordType.BLOOD_GLUCOSE,
                }:
                    values = values[values > 0]
                if not values.size:
                    continue
                summary = {
                    'record_type': record_type,
                    'unit': unit,
                    **_statistics(values),
                }
            summaries.append(summary)

    return summaries
