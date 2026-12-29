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
        if is_end:
            if value == date.max:
                bound = datetime.combine(value, time.max)
                lookup = 'recorded_at__lte'
            else:
                bound = datetime.combine(value, time.min) + timedelta(days=1)
                lookup = 'recorded_at__lt'
        else:
            bound = datetime.combine(value, time.min)
            lookup = 'recorded_at__gte'
        try:
            aware_bound = timezone.make_aware(bound, timezone.get_current_timezone())
        except (OverflowError, ValueError) as error:
            raise ValidationError('The date filter is out of range.') from error
        return lookup, aware_bound

    raise ValidationError('Date filters must be dates or datetimes.')


def _validate_query_bounds(start_date, end_date, record_type):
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

    return start_filter, end_filter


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

    start_filter, end_filter = _validate_query_bounds(
        start_date,
        end_date,
        record_type,
    )

    records = HealthRecord.objects.filter(user=user)
    if start_filter:
        records = records.filter(**{start_filter[0]: start_filter[1]})
    if end_filter:
        records = records.filter(**{end_filter[0]: end_filter[1]})
    if record_type is not None:
        records = records.filter(record_type=record_type)
    return records


def validate_records_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and return a normalized, privacy-safe copy."""
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError('Expected a Pandas DataFrame.')

    missing_columns = set(DATAFRAME_COLUMNS) - set(dataframe.columns)
    if missing_columns:
        missing = ', '.join(sorted(missing_columns))
        raise ValidationError(f'The analytics data is missing required columns: {missing}.')

    normalized = dataframe.copy().reindex(columns=DATAFRAME_COLUMNS)
    normalized['recorded_at'] = pd.to_datetime(
        normalized['recorded_at'],
        errors='coerce',
        utc=True,
    )
    for column in ('systolic', 'diastolic', 'measurement_value'):
        normalized[column] = pd.to_numeric(normalized[column], errors='coerce')
    return normalized


def filter_records_dataframe(
    dataframe: pd.DataFrame,
    *,
    start_date=None,
    end_date=None,
    record_type=None,
) -> pd.DataFrame:
    """Validate and filter a normalized records DataFrame using queryset semantics."""
    start_filter, end_filter = _validate_query_bounds(
        start_date,
        end_date,
        record_type,
    )
    normalized = validate_records_dataframe(dataframe)
    if normalized.empty:
        return normalized

    mask = pd.Series(True, index=normalized.index)
    if start_filter:
        start_bound = pd.Timestamp(start_filter[1]).tz_convert('UTC')
        mask &= normalized['recorded_at'] >= start_bound
    if end_filter:
        lookup, end_value = end_filter
        end_bound = pd.Timestamp(end_value).tz_convert('UTC')
        if lookup.endswith('__lt'):
            mask &= normalized['recorded_at'] < end_bound
        else:
            mask &= normalized['recorded_at'] <= end_bound
    if record_type is not None:
        mask &= normalized['record_type'] == record_type

    return normalized.loc[mask].copy().reset_index(drop=True)


def resolve_records_dataframe(
    user,
    *,
    start_date=None,
    end_date=None,
    record_type=None,
    dataframe: pd.DataFrame | None = None,
    fetcher=None,
) -> pd.DataFrame:
    """Return an authenticated user's records, reusing a supplied DataFrame when provided."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to access health records.')

    if dataframe is None:
        fetch = fetcher or get_user_records_dataframe
        return fetch(
            user,
            start_date=start_date,
            end_date=end_date,
            record_type=record_type,
        )

    return filter_records_dataframe(
        dataframe,
        start_date=start_date,
        end_date=end_date,
        record_type=record_type,
    )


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
    rows = records.order_by('recorded_at', 'pk').values(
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


def get_user_records_dataframe_for_ranges(
    user,
    ranges,
) -> pd.DataFrame:
    """Return normalized records matching any supplied (start, end) range in one SQL query."""
    if not getattr(user, 'is_authenticated', False):
        raise PermissionDenied('Authentication is required to access health records.')

    from django.db.models import Q

    combined_q = Q()
    has_unbounded = False
    for start_date, end_date in ranges:
        start_filter, end_filter = _validate_query_bounds(start_date, end_date, None)
        if not start_filter and not end_filter:
            has_unbounded = True
            break
        range_q = Q()
        if start_filter:
            range_q &= Q(**{start_filter[0]: start_filter[1]})
        if end_filter:
            range_q &= Q(**{end_filter[0]: end_filter[1]})
        combined_q |= range_q

    records = HealthRecord.objects.filter(user=user)
    if not has_unbounded and ranges:
        records = records.filter(combined_q)

    rows = records.order_by('recorded_at', 'pk').values(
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
