from dataclasses import dataclass

from health_records.models import HealthRecord

ALGORITHM_LINEAR_REGRESSION = 'linear_regression'
ALGORITHM_RANDOM_FOREST = 'random_forest'
ALGORITHM_ISOLATION_FOREST = 'isolation_forest'

REGRESSION_ALGORITHMS = (
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
)

ALL_ALGORITHMS = (
    ALGORITHM_LINEAR_REGRESSION,
    ALGORITHM_RANDOM_FOREST,
    ALGORITHM_ISOLATION_FOREST,
)

ALGORITHM_LABELS = {
    ALGORITHM_LINEAR_REGRESSION: 'Linear Regression (Baseline)',
    ALGORITHM_RANDOM_FOREST: 'Random Forest Regressor',
    ALGORITHM_ISOLATION_FOREST: 'Isolation Forest (Anomaly Detection)',
}

MODEL_STATUS_ACTIVE = 'active'
MODEL_STATUS_VERIFIED = 'verified'
MODEL_STATUS_RETIRED = 'retired'
MODEL_STATUS_FAILED = 'failed'

VALID_MODEL_STATUSES = (
    MODEL_STATUS_ACTIVE,
    MODEL_STATUS_VERIFIED,
    MODEL_STATUS_RETIRED,
    MODEL_STATUS_FAILED,
)

MIN_OBSERVATIONS_LINEAR = 12
MIN_OBSERVATIONS_RANDOM_FOREST = 20
MIN_OBSERVATIONS_ANOMALY = 12

MIN_TRAIN_SAMPLES = 6
MIN_TEST_SAMPLES_FOR_EVAL = 2
MIN_TEST_SAMPLES_FOR_R2 = 2
MIN_TEST_SAMPLES_FOR_UNCERTAINTY = 3
SMALL_DATASET_WARNING_THRESHOLD = 30
DEFAULT_TEST_FRACTION = 0.25

DEFAULT_PREDICTION_HORIZON_DAYS = 7
MIN_PREDICTION_HORIZON_DAYS = 1
MAX_PREDICTION_HORIZON_DAYS = 14

FEATURE_SCHEMA_VERSION = '1.0'
REGISTRY_SCHEMA_VERSION = '2.0'
MAX_MODEL_ARTIFACT_BYTES = 25 * 1024 * 1024
MAX_METADATA_BYTES = 1024 * 1024
MAX_REGISTRY_BYTES = 2 * 1024 * 1024
MAX_ANOMALY_HISTORY_BYTES = 1024 * 1024
MAX_VERSIONS_PER_METRIC_ALGORITHM = 5
MAX_FAILED_TRAINING_RECORDS = 10
MAX_ANOMALY_HISTORY_ENTRIES = 50
MAX_ACTUAL_VS_PREDICTED_POINTS = 30

# Model freshness & staleness thresholds.
MODEL_STALE_AFTER_DAYS = 30
MODEL_STALE_NEW_OBSERVATIONS_THRESHOLD = 5

# Training safety & local resource limits.
TRAINING_LOCK_STALE_SECONDS = 300
REGISTRY_LOCK_TIMEOUT_SECONDS = 15.0
MAX_TRAINING_OBSERVATIONS = 5000
MAX_TRAINING_DURATION_SECONDS = 30.0
RANDOM_FOREST_N_ESTIMATORS = 100
RANDOM_FOREST_MAX_DEPTH = 6
RANDOM_FOREST_MIN_SAMPLES_LEAF = 2

EXPERIMENTAL_PREDICTION_DISCLAIMER = (
    'Experimental estimate only: predictions are statistical extrapolations from '
    'your own past measurements and are not a medical diagnosis, prognosis, or '
    'treatment recommendation.'
)

INTERVAL_DISCLAIMER = (
    'Empirical residual intervals reflect historical holdout error spread only; '
    'they are not clinical confidence intervals or guarantees of future values.'
)

ANOMALY_DETECTION_DISCLAIMER = (
    'Statistical outlier detection highlights measurements that differ from '
    'your own historical recording patterns. Unusual observations are not '
    'automatically medical problems, diagnoses, or emergencies.'
)

SMALL_DATASET_LIMITATION = (
    'Small personal datasets (< 30 observations) yield high evaluation variance; '
    'metrics can shift substantially with just a few new records.'
)

SYNTHETIC_BENCHMARK_LIMITATION = (
    'Results on synthetic test data verify pipeline mechanics only and do not '
    'establish real-world predictive accuracy or clinical validity.'
)

MODEL_LIMITATIONS = (
    'Models are trained exclusively on your personal HealthIQ records and cannot generalize beyond your logged history.',
    'Small personal datasets, irregular logging intervals, and unrecorded lifestyle or medication changes limit forecast accuracy.',
    'Iterative multi-day predictions compound estimation error over longer horizons (up to 14 days).',
    'Empirical residual intervals are statistical error bands only, not clinical confidence intervals.',
    SYNTHETIC_BENCHMARK_LIMITATION,
    'Models are experimental analytical tools only and are not clinically validated or production medical devices.',
)


@dataclass(frozen=True, slots=True)
class MLMetricSpec:
    key: str
    slug: str
    record_type: str
    value_column: str
    unit: str
    label: str
    valid_min: float
    valid_max: float
    min_inclusive: bool = True


SUPPORTED_ML_METRICS: dict[str, MLMetricSpec] = {
    'blood_pressure:systolic': MLMetricSpec(
        key='blood_pressure:systolic',
        slug='blood_pressure_systolic',
        record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
        value_column='systolic',
        unit=HealthRecord.Unit.MMHG,
        label='Blood Pressure — Systolic',
        valid_min=1.0,
        valid_max=500.0,
        min_inclusive=True,
    ),
    'blood_pressure:diastolic': MLMetricSpec(
        key='blood_pressure:diastolic',
        slug='blood_pressure_diastolic',
        record_type=HealthRecord.RecordType.BLOOD_PRESSURE,
        value_column='diastolic',
        unit=HealthRecord.Unit.MMHG,
        label='Blood Pressure — Diastolic',
        valid_min=1.0,
        valid_max=400.0,
        min_inclusive=True,
    ),
    'heart_rate:value': MLMetricSpec(
        key='heart_rate:value',
        slug='heart_rate_bpm',
        record_type=HealthRecord.RecordType.HEART_RATE,
        value_column='measurement_value',
        unit=HealthRecord.Unit.BPM,
        label='Heart Rate',
        valid_min=0.0,
        valid_max=1000.0,
        min_inclusive=False,
    ),
    'blood_glucose:value': MLMetricSpec(
        key='blood_glucose:value',
        slug='blood_glucose_mg_dl',
        record_type=HealthRecord.RecordType.BLOOD_GLUCOSE,
        value_column='measurement_value',
        unit=HealthRecord.Unit.MG_DL,
        label='Blood Glucose',
        valid_min=0.0,
        valid_max=10000.0,
        min_inclusive=False,
    ),
    'body_temperature:value:c': MLMetricSpec(
        key='body_temperature:value:c',
        slug='body_temperature_c',
        record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
        value_column='measurement_value',
        unit=HealthRecord.Unit.CELSIUS,
        label='Body Temperature (°C)',
        valid_min=-100.0,
        valid_max=100.0,
        min_inclusive=True,
    ),
    'body_temperature:value:f': MLMetricSpec(
        key='body_temperature:value:f',
        slug='body_temperature_f',
        record_type=HealthRecord.RecordType.BODY_TEMPERATURE,
        value_column='measurement_value',
        unit=HealthRecord.Unit.FAHRENHEIT,
        label='Body Temperature (°F)',
        valid_min=-148.0,
        valid_max=212.0,
        min_inclusive=True,
    ),
}
