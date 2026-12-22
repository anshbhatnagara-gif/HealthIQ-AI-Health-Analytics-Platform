from datetime import date, datetime, time, timedelta
import pandas as pd
from django.core.exceptions import PermissionDenied, ValidationError
from django.utils import timezone

from health_records.models import HealthRecord


DATAFRAME_COLUMNS = (
    'record_id',
    'record_type',
    'recorded_at',
    'systolic',
    'diastolic',
    'measurement_value',
    'unit',
)


def _date_filter(value, *, is_end):
    if value is None:
        return None

    if isinstance(value, datetime):
        bound = value
        if timezone.is_naive(bound):
            bound = timezone.make_aware(bound, timezone.get_current_timezone())
        return ('recorded_at__lte' if is_end else 'recorded_at__gte', bound)

    if isinstance(value, date):
        bound = datetime.combine(value, time.min)
        if is_end:
            try:
                bound += timedelta(days=1)
            except OverflowError as error:
                raise ValidationError('The end date is out of range.') from error
            lookup = 'recorded_at__lt'
        else:
            lookup = 'recorded_at__gte'
        return lookup, timezone.make_aware(bound, timezone.get_current_timezone())

    raise ValidationError('Date filters must be dates or datetimes.')


def get_user_records_queryset(
    user,
    *,
    start_date=None,
    end_date=None,
    record_type=None,
):
    """Return records owned by an authenticated user, optionally date/type filtered."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to access health records.')

    start_filter = _date_filter(start_date, is_end=False)
    end_filter = _date_filter(end_date, is_end=True)

    if start_filter and end_filter:
        start_bound = start_filter[1]
        end_bound = end_filter[1]
        invalid_range = (
            start_bound >= end_bound
            if end_filter[0].endswith('__lt')
            else start_bound > end_bound
        )
        if invalid_range:
            raise ValidationError('The start of the date range must not follow its end.')

    if record_type is not None and record_type not in HealthRecord.RecordType.values:
        raise ValidationError({'record_type': 'Select a supported health-record type.'})

    records = HealthRecord.objects.filter(user=user)
    if start_filter:
        records = records.filter(**{start_filter[0]: start_filter[1]})
    if end_filter:
        records = records.filter(**{end_filter[0]: end_filter[1]})
    if record_type is not None:
        records = records.filter(record_type=record_type)
    return records


def get_user_records_dataframe(
    user,
    *,
    start_date=None,
    end_date=None,
    record_type=None,
):
    """Return normalized, chart-ready data without notes or account identifiers."""
    records = get_user_records_queryset(
        user,
        start_date=start_date,
        end_date=end_date,
        record_type=record_type,
    )
    rows = records.values(
        'id',
        'record_type',
        'recorded_at',
        'systolic',
        'diastolic',
        'measurement_value',
        'unit',
    )
    dataframe = pd.DataFrame.from_records(rows)
    dataframe = dataframe.rename(columns={'id': 'record_id'})
    dataframe = dataframe.reindex(columns=DATAFRAME_COLUMNS)

    dataframe['recorded_at'] = pd.to_datetime(
        dataframe['recorded_at'],
        errors='coerce',
        utc=True,
    )
    for column in ('systolic', 'diastolic', 'measurement_value'):
        dataframe[column] = pd.to_numeric(dataframe[column], errors='coerce')
    return dataframe


def get_user_record_time_series(
    user,
    record_type,
    *,
    start_date=None,
    end_date=None,
):
    """Return one owner's measurements in ascending time order for charting."""
    dataframe = get_user_records_dataframe(
        user,
        start_date=start_date,
        end_date=end_date,
        record_type=record_type,
    )
    return prepare_time_series_dataframe(dataframe)


def prepare_time_series_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Sort a normalized record DataFrame chronologically and remove invalid timestamps."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError('Expected a Pandas DataFrame.')
    if 'recorded_at' not in dataframe.columns:
        if dataframe.empty:
            return dataframe.copy()
        raise ValidationError('The analytics data is missing the recorded_at column.')

    return (
        dataframe.copy()
        .dropna(subset=['recorded_at'])
        .sort_values('recorded_at', kind='stable')
        .reset_index(drop=True)
    )
