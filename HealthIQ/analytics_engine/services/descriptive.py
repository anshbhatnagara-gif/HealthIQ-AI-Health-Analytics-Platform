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


def _statistics(values):
    return {
        'count': int(values.size),
        'mean': float(np.mean(values)),
        'median': float(np.median(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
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
                    'mean_systolic': float(np.mean(systolic[valid])),
                    'median_systolic': float(np.median(systolic[valid])),
                    'min_systolic': float(np.min(systolic[valid])),
                    'max_systolic': float(np.max(systolic[valid])),
                    'mean_diastolic': float(np.mean(diastolic[valid])),
                    'median_diastolic': float(np.median(diastolic[valid])),
                    'min_diastolic': float(np.min(diastolic[valid])),
                    'max_diastolic': float(np.max(diastolic[valid])),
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
