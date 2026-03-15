from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

DATASET_URL = "https://zenodo.org/records/3898465/files/tourism_monthly_dataset.zip?download=1"
RAW_ZIP = RAW / "tourism_monthly_dataset.zip"
RAW_TS = RAW / "tourism_monthly_dataset.ts"
DATA_CSV = PROCESSED / "tourism_monthly_long.csv"
META_CSV = PROCESSED / "tourism_monthly_series_metadata.csv"

RANDOM_SEED = 42
FREQ = "MS"
SEASON_LENGTH = 12
HORIZON = 24
VALIDATION_HORIZON = 24
BASE_LAGS = tuple(range(1, 12))
SEASONAL_LAGS = (12, 24)
FOURIER_ORDER = 3

FEATURE_SETS = [
    {"name": "lags", "label": "Лаги", "use_seasonal_lags": False, "use_calendar": False, "use_fourier": False},
    {"name": "seasonal", "label": "Лаги + сезонные лаги", "use_seasonal_lags": True, "use_calendar": False, "use_fourier": False},
    {"name": "calendar", "label": "Лаги + календарь", "use_seasonal_lags": False, "use_calendar": True, "use_fourier": False},
    {"name": "fourier", "label": "Лаги + Fourier", "use_seasonal_lags": False, "use_calendar": False, "use_fourier": True},
    {"name": "seasonal_calendar", "label": "Лаги + сезонные лаги + календарь", "use_seasonal_lags": True, "use_calendar": True, "use_fourier": False},
    {"name": "seasonal_fourier", "label": "Лаги + сезонные лаги + Fourier", "use_seasonal_lags": True, "use_calendar": False, "use_fourier": True},
    {"name": "all", "label": "Лаги + сезонные лаги + календарь + Fourier", "use_seasonal_lags": True, "use_calendar": True, "use_fourier": True}
]

CATBOOST_PARAMS = {
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "iterations": 1500,
    "learning_rate": 0.05,
    "depth": 8,
    "l2_leaf_reg": 5.0,
    "bootstrap_type": "Bernoulli",
    "subsample": 0.8,
    "random_strength": 1.0,
    "min_data_in_leaf": 20,
    "random_seed": RANDOM_SEED,
    "od_type": "Iter",
    "od_wait": 100,
    "allow_writing_files": False,
    "thread_count": -1,
    "verbose": False
}