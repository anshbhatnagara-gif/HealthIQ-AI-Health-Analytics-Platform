from dataclasses import dataclass

import pandas as pd
from django.core.exceptions import ValidationError

from .constants import DEFAULT_TEST_FRACTION, MIN_TEST_SAMPLES_FOR_EVAL, MIN_TRAIN_SAMPLES


@dataclass(frozen=True, slots=True)
class ChronologicalSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    train_timestamps: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    test_timestamps: pd.Series
    split_index: int
    train_cutoff_at: str


def chronological_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    timestamps: pd.Series,
    *,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    min_train: int = MIN_TRAIN_SAMPLES,
    min_test: int = MIN_TEST_SAMPLES_FOR_EVAL,
) -> ChronologicalSplit:
    """Split time-ordered observations chronologically without random shuffling."""
    n = len(X)
    if n != len(y) or n != len(timestamps):
        raise ValidationError('Feature, target, and timestamp lengths must match.')
    if n < min_train + min_test:
        raise ValidationError(
            f'Insufficient feature rows ({n}) for chronological split '
            f'(minimum {min_train + min_test} required).'
        )

    ts = pd.to_datetime(timestamps, utc=True).reset_index(drop=True)
    if not ts.is_monotonic_increasing:
        raise ValidationError('Timestamps must be chronologically ordered before splitting.')

    desired_test = max(min_test, int(round(n * test_fraction)))
    split_idx = n - desired_test
    if split_idx < min_train:
        split_idx = min_train
    if n - split_idx < min_test:
        raise ValidationError('Insufficient test samples after enforcing minimum training window.')

    train_ts = ts.iloc[:split_idx].reset_index(drop=True)
    test_ts = ts.iloc[split_idx:].reset_index(drop=True)

    # Strictly enforce temporal boundary: no test timestamp may precede or equal train cutoff.
    if train_ts.iloc[-1] >= test_ts.iloc[0]:
        raise ValidationError(
            'Chronological split boundary violation: test timestamps must strictly follow training timestamps.'
        )

    return ChronologicalSplit(
        X_train=X.iloc[:split_idx].reset_index(drop=True),
        y_train=y.iloc[:split_idx].reset_index(drop=True),
        train_timestamps=train_ts,
        X_test=X.iloc[split_idx:].reset_index(drop=True),
        y_test=y.iloc[split_idx:].reset_index(drop=True),
        test_timestamps=test_ts,
        split_index=split_idx,
        train_cutoff_at=train_ts.iloc[-1].isoformat(),
    )
