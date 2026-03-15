import numpy as np
import pandas as pd
from typing import Any
from catboost import CatBoostRegressor
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, Naive, SeasonalNaive
from src.data import SeriesData

EPS = 1e-8
GROUP_ORDER = ["Низкая", "Средняя", "Высокая"]
HORIZON_BLOCKS = {"1-6": (1, 6), "7-12": (7, 12), "13-18": (13, 18), "19-24": (19, 24)}
DROP_COLUMNS = {"target", "y_true", "scale", "ds"}


def get_lags(feature_set: dict, base_lags: tuple[int, ...], seasonal_lags: tuple[int, ...]) -> tuple[int, ...]:
    lags = list(base_lags)
    if feature_set["use_seasonal_lags"]:
        lags.extend(seasonal_lags)
    return tuple(sorted(set(lags)))


def cat_columns(feature_set: dict) -> list[str]:
    columns = ["unique_id", "horizon"]
    if feature_set["use_calendar"]:
        columns.extend(["month", "quarter"])
    return columns


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column not in DROP_COLUMNS]


def cast_categories(frame: pd.DataFrame, columns: list[str]):
    for column in columns:
        if column in frame.columns:
            frame[column] = frame[column].astype("category")


def add_time_features(payload: dict[str, np.ndarray], dates: pd.DatetimeIndex, feature_set: dict, season_length: int, fourier_order: int):
    if feature_set["use_calendar"]:
        payload["month"] = dates.month.to_numpy(dtype=np.int16)
        payload["quarter"] = dates.quarter.to_numpy(dtype=np.int16)
    if feature_set["use_fourier"]:
        month_index = dates.year.to_numpy(dtype=np.int32) * season_length + dates.month.to_numpy(dtype=np.int32)
        for order in range(1, fourier_order + 1):
            angle = 2.0 * np.pi * order * month_index / season_length
            payload[f"fourier_sin_{order}"] = np.sin(angle).astype(np.float32)
            payload[f"fourier_cos_{order}"] = np.cos(angle).astype(np.float32)


def make_train_frame(
    series_dict: dict[str, SeriesData],
    observed: dict[str, int],
    scales: dict[str, float],
    feature_set: dict,
    base_lags: tuple[int, ...],
    seasonal_lags: tuple[int, ...],
    horizon: int,
    season_length: int,
    fourier_order: int,
) -> pd.DataFrame:
    lags = get_lags(feature_set, base_lags, seasonal_lags)
    max_lag = max(lags)
    parts = []
    for unique_id, series in series_dict.items():
        length = observed[unique_id]
        if length <= max_lag + horizon:
            continue
        scale = scales[unique_id]
        y = series.y / scale
        cutoffs = np.arange(max_lag - 1, length - horizon, dtype=np.int32)
        horizons = np.tile(np.arange(1, horizon + 1, dtype=np.int16), len(cutoffs))
        cutoffs_rep = np.repeat(cutoffs, horizon)
        target_idx = cutoffs_rep + horizons
        payload = {
            "unique_id": np.full(len(target_idx), unique_id, dtype=object),
            "horizon": horizons,
            "target": y[target_idx].astype(np.float32),
        }
        for lag in lags:
            payload[f"lag_{lag}"] = np.repeat(y[cutoffs - lag + 1].astype(np.float32), horizon)
        add_time_features(payload, pd.DatetimeIndex(series.ds[target_idx]), feature_set, season_length, fourier_order)
        parts.append(pd.DataFrame(payload))
    return pd.concat(parts, ignore_index=True)


def make_test_frame(
    series_dict: dict[str, SeriesData],
    observed: dict[str, int],
    scales: dict[str, float],
    feature_set: dict,
    base_lags: tuple[int, ...],
    seasonal_lags: tuple[int, ...],
    horizon: int,
    season_length: int,
    fourier_order: int,
) -> pd.DataFrame:
    lags = get_lags(feature_set, base_lags, seasonal_lags)
    parts = []
    for unique_id, series in series_dict.items():
        length = observed[unique_id]
        scale = scales[unique_id]
        y = series.y / scale
        cutoff = length - 1
        horizons = np.arange(1, horizon + 1, dtype=np.int16)
        target_idx = cutoff + horizons
        payload = {
            "unique_id": np.full(horizon, unique_id, dtype=object),
            "horizon": horizons,
            "target": y[target_idx].astype(np.float32),
            "y_true": series.y[target_idx].astype(np.float32),
            "scale": np.full(horizon, scale, dtype=np.float32),
            "ds": pd.DatetimeIndex(series.ds[target_idx]).to_numpy(),
        }
        for lag in lags:
            payload[f"lag_{lag}"] = np.full(horizon, y[cutoff - lag + 1], dtype=np.float32)
        add_time_features(payload, pd.DatetimeIndex(series.ds[target_idx]), feature_set, season_length, fourier_order)
        parts.append(pd.DataFrame(payload))
    return pd.concat(parts, ignore_index=True)


def history_frame(series_dict: dict[str, SeriesData], observed: dict[str, int]) -> pd.DataFrame:
    rows = []
    for unique_id, series in series_dict.items():
        length = observed[unique_id]
        for ds_value, y_value in zip(series.ds[:length], series.y[:length], strict=True):
            rows.append({"unique_id": unique_id, "ds": ds_value, "y": float(y_value)})
    return pd.DataFrame(rows).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def future_truth(series_dict: dict[str, SeriesData], observed: dict[str, int], horizon: int) -> pd.DataFrame:
    rows = []
    for unique_id, series in series_dict.items():
        length = observed[unique_id]
        for step, (ds_value, y_value) in enumerate(
            zip(series.ds[length : length + horizon], series.y[length : length + horizon], strict=True),
            start=1,
        ):
            rows.append({"unique_id": unique_id, "ds": ds_value, "horizon": step, "y_true": float(y_value)})
    return pd.DataFrame(rows).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def run_baselines(
    series_dict: dict[str, SeriesData],
    observed: dict[str, int],
    horizon: int,
    season_length: int,
    freq: str,
) -> pd.DataFrame:
    forecasts = StatsForecast(
        models=[
            Naive(alias="Naive"),
            SeasonalNaive(season_length=season_length, alias="SeasonalNaive"),
            AutoTheta(season_length=season_length, decomposition_type="additive", alias="AutoTheta"),
            AutoETS(season_length=season_length, model="ZZZ", alias="AutoETS"),
        ],
        freq=freq,
        n_jobs=1,
    ).forecast(df=history_frame(series_dict, observed), h=horizon)
    predictions = forecasts.melt(id_vars=["unique_id", "ds"], var_name="model", value_name="y_pred")
    predictions["horizon"] = predictions.groupby(["unique_id", "model"]).cumcount() + 1
    result = predictions.merge(future_truth(series_dict, observed, horizon), on=["unique_id", "ds", "horizon"], how="left")
    return result[["model", "unique_id", "ds", "horizon", "y_true", "y_pred"]].sort_values(["model", "unique_id", "horizon"])


def fit_validation_model(
    train_frame: pd.DataFrame,
    valid_frame: pd.DataFrame,
    categorical: list[str],
    params: dict[str, Any],
) -> tuple[CatBoostRegressor, list[str]]:
    columns = feature_columns(train_frame)
    model = CatBoostRegressor(**params)
    model.fit(
        train_frame[columns],
        train_frame["target"],
        eval_set=(valid_frame[columns], valid_frame["target"]),
        cat_features=[column for column in categorical if column in columns],
    )
    return model, columns


def best_iteration(model: CatBoostRegressor, fallback: int) -> int:
    value = model.get_best_iteration()
    if value is None or value < 0:
        return fallback
    return max(int(value) + 1, 50)


def refit_model(
    train_frame: pd.DataFrame,
    columns: list[str],
    categorical: list[str],
    params: dict[str, Any],
    iterations: int,
) -> CatBoostRegressor:
    params = dict(params)
    params["iterations"] = int(iterations)
    params.pop("od_type", None)
    params.pop("od_wait", None)
    model = CatBoostRegressor(**params)
    model.fit(
        train_frame[columns],
        train_frame["target"],
        cat_features=[column for column in categorical if column in columns],
    )
    return model


def prediction_frame(model_name: str, frame: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    result = frame[["unique_id", "ds", "horizon", "y_true", "scale"]].copy()
    result["model"] = model_name
    result["y_pred"] = np.clip(prediction * result["scale"], a_min=0.0, a_max=None)
    return result[["model", "unique_id", "ds", "horizon", "y_true", "y_pred"]]


def feature_importance(model: CatBoostRegressor) -> pd.DataFrame:
    table = model.get_feature_importance(prettified=True)
    table = table.rename(columns={"Feature Id": "feature", "Importances": "importance"})
    table["importance"] = table["importance"].astype(float)
    return table


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    denom = np.abs(y_true) + np.abs(y_pred)
    return 200.0 * np.abs(y_true - y_pred) / np.clip(denom, EPS, None)


def evaluate(predictions: pd.DataFrame, mase_scales: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = predictions.copy()
    frame["mase_scale"] = frame["unique_id"].map(mase_scales)
    frame["smape_point"] = smape(frame["y_true"].to_numpy(dtype=float), frame["y_pred"].to_numpy(dtype=float))
    frame["abs_error"] = np.abs(frame["y_true"] - frame["y_pred"])
    frame["sq_error"] = (frame["y_true"] - frame["y_pred"]) ** 2
    frame["mase_point"] = frame["abs_error"] / frame["mase_scale"].clip(lower=EPS)
    per_series = (
        frame.groupby(["model", "unique_id"], as_index=False)
        .agg(smape=("smape_point", "mean"), mase=("mase_point", "mean"), rmse=("sq_error", lambda x: float(np.sqrt(np.mean(x)))))
        .sort_values(["model", "unique_id"])
        .reset_index(drop=True)
    )
    overall = (
        per_series.groupby("model", as_index=False)[["smape", "mase", "rmse"]]
        .mean()
        .sort_values(["mase", "smape", "rmse"])
        .reset_index(drop=True)
    )
    horizon = (
        frame.groupby(["model", "horizon"], as_index=False)
        .agg(smape=("smape_point", "mean"), mase=("mase_point", "mean"), rmse=("sq_error", lambda x: float(np.sqrt(np.mean(x)))))
        .sort_values(["model", "horizon"])
        .reset_index(drop=True)
    )
    return overall, per_series, horizon


def by_strength(per_series: pd.DataFrame, strength: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    merged = per_series.merge(strength[["unique_id", "seasonality_strength", "strength_group"]], on="unique_id", how="left")
    merged["strength_group"] = pd.Categorical(merged["strength_group"], categories=GROUP_ORDER, ordered=True)
    summary = (
        merged.groupby(["model", "strength_group"], observed=True, as_index=False)[["smape", "mase", "rmse"]]
        .mean()
        .sort_values(["strength_group", "mase", "smape"])
        .reset_index(drop=True)
    )
    return merged, summary


def comparison(overall: pd.DataFrame, lag_model: str = "Лаги", seasonal_naive: str = "SeasonalNaive") -> pd.DataFrame:
    table = overall.copy()
    lag_mase = table.loc[table["model"] == lag_model, "mase"].iloc[0]
    snaive_mase = table.loc[table["model"] == seasonal_naive, "mase"].iloc[0]
    table["vs_lags_pct"] = 100.0 * (lag_mase - table["mase"]) / lag_mase
    table["vs_snaive_pct"] = 100.0 * (snaive_mase - table["mase"]) / snaive_mase
    return table


def example_series(strength: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group in GROUP_ORDER:
        frame = strength.loc[strength["strength_group"] == group].copy()
        median = frame["seasonality_strength"].median()
        frame["distance"] = (frame["seasonality_strength"] - median).abs()
        rows.append(frame.sort_values(["distance", "unique_id"]).iloc[0].drop(labels=["distance"]))
    return pd.DataFrame(rows).reset_index(drop=True)


def horizon_blocks(horizon: pd.DataFrame) -> pd.DataFrame:
    block = []
    for value in horizon["horizon"]:
        for label, (left, right) in HORIZON_BLOCKS.items():
            if left <= value <= right:
                block.append(label)
                break
    frame = horizon.copy()
    frame["horizon_block"] = pd.Categorical(block, categories=list(HORIZON_BLOCKS), ordered=True)
    return (
        frame.groupby(["model", "horizon_block"], observed=True, as_index=False)[["smape", "mase", "rmse"]]
        .mean()
        .sort_values(["horizon_block", "mase", "smape"])
        .reset_index(drop=True)
    )


def calendar_gain(per_series_strength: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = per_series_strength.loc[per_series_strength["model"].isin(["Лаги", "Лаги + календарь"])].copy()
    points = (
        frame.pivot_table(
            index=["unique_id", "strength_group", "seasonality_strength"],
            columns="model",
            values="mase",
            observed=False,
        )
        .reset_index()
        .rename_axis(columns=None)
    )
    points["calendar_gain_mase"] = points["Лаги"] - points["Лаги + календарь"]
    summary = (
        points.groupby("strength_group", as_index=False, observed=False)["calendar_gain_mase"]
        .agg(["mean", "median"])
        .reset_index()
        .rename(columns={"mean": "mean_calendar_gain_mase", "median": "median_calendar_gain_mase"})
    )
    return points, summary