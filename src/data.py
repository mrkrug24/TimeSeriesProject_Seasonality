import json
import shutil
import zipfile
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import dataclass
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf


@dataclass
class SeriesData:
    unique_id: str
    ds: np.ndarray
    y: np.ndarray


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def ensure_dirs(paths: list[Path]):
    for path in paths:
        ensure_dir(path)


def to_json(value):
    if isinstance(value, dict):
        return {key: to_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_json(item) for item in value]
    if isinstance(value, tuple):
        return [to_json(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: Path, payload: dict):
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(to_json(payload), file, ensure_ascii=False, indent=2)


def download_data(url: str, zip_path: Path, ts_path: Path):
    ensure_dir(zip_path.parent)
    if ts_path.exists():
        return ts_path
    if not zip_path.exists():
        urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as archive:
        member = next(name for name in archive.namelist() if name.endswith(".ts"))
        extracted = Path(archive.extract(member, ts_path.parent))
        if extracted != ts_path:
            if ts_path.exists():
                ts_path.unlink()
            shutil.move(str(extracted), str(ts_path))
    return ts_path


def parse_data(ts_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, meta = [], []
    for raw_line in ts_path.read_text(encoding="latin-1").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("@"):
            continue
        unique_id, start_date, values_blob = line.split(":", 2)
        values = np.fromstring(values_blob, sep=",", dtype=float)
        start = pd.to_datetime(start_date)
        ds = pd.date_range(start=start, periods=len(values), freq="MS")
        meta.append(
            {
                "unique_id": unique_id,
                "start_timestamp": start,
                "n_obs": len(values),
                "y_min": float(values.min()),
                "y_max": float(values.max()),
                "y_mean": float(values.mean())
            }
        )
        for timestamp, target in zip(ds, values, strict=True):
            rows.append({"unique_id": unique_id, "ds": timestamp, "y": float(target)})
    data = pd.DataFrame(rows).sort_values(["unique_id", "ds"]).reset_index(drop=True)
    meta = pd.DataFrame(meta).sort_values("unique_id").reset_index(drop=True)
    return data, meta


def load_data(url: str, zip_path: Path, ts_path: Path, data_path: Path, meta_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dir(data_path.parent)
    if data_path.exists() and meta_path.exists():
        data = pd.read_csv(data_path, parse_dates=["ds"])
        meta = pd.read_csv(meta_path, parse_dates=["start_timestamp"])
        return data, meta
    ts_path = download_data(url, zip_path, ts_path)
    data, meta = parse_data(ts_path)
    data.to_csv(data_path, index=False)
    meta.to_csv(meta_path, index=False)
    return data, meta


def make_series_dict(data: pd.DataFrame) -> dict[str, SeriesData]:
    result = {}
    for unique_id, frame in data.groupby("unique_id", sort=True):
        frame = frame.sort_values("ds")
        result[unique_id] = SeriesData(unique_id, frame["ds"].to_numpy(), frame["y"].to_numpy(dtype=float))
    return result


def make_split(series_dict: dict[str, SeriesData], validation_horizon: int, test_horizon: int) -> pd.DataFrame:
    rows = []
    for unique_id, series in series_dict.items():
        total = len(series.y)
        train = total - validation_horizon - test_horizon
        train_val = total - test_horizon
        if train <= 0:
            raise ValueError(f"Недостаточно истории для {unique_id}")
        rows.append({"unique_id": unique_id, "n_total": total, "train_size": train, "train_val_size": train_val})
    return pd.DataFrame(rows).sort_values("unique_id").reset_index(drop=True)


def observed_lengths(split: pd.DataFrame, stage: str) -> dict[str, int]:
    column = "train_size" if stage == "validation" else "train_val_size"
    return dict(zip(split["unique_id"], split[column], strict=True))


def scale_map(series_dict: dict[str, SeriesData], observed: dict[str, int]) -> dict[str, float]:
    return {
        unique_id: max(float(np.mean(series_dict[unique_id].y[:length])), 1.0)
        for unique_id, length in observed.items()
    }


def mase_scale_map(series_dict: dict[str, SeriesData], observed: dict[str, int], season_length: int) -> dict[str, float]:
    scales = {}
    for unique_id, length in observed.items():
        history = series_dict[unique_id].y[:length]
        if len(history) > season_length:
            diffs = np.abs(history[season_length:] - history[:-season_length])
            scale = float(np.mean(diffs))
        else:
            diffs = np.abs(np.diff(history))
            scale = float(np.mean(diffs)) if len(diffs) else 1.0
        scales[unique_id] = max(scale, 1e-8)
    return scales


def strength_table(series_dict: dict[str, SeriesData], observed: dict[str, int], season_length: int) -> pd.DataFrame:
    rows = []
    for unique_id, length in observed.items():
        history = series_dict[unique_id].y[:length]
        lag12 = float(acf(history, nlags=season_length * 2, fft=False)[season_length])
        stl = STL(history, period=season_length, robust=True).fit()
        denom = np.var(stl.resid + stl.seasonal)
        strength = 0.0 if denom <= 1e-12 else max(0.0, 1.0 - np.var(stl.resid) / denom)
        rows.append(
            {
                "unique_id": unique_id,
                "history_length": length,
                "seasonality_strength": float(strength),
                "acf_lag_12": lag12
            }
        )
    table = pd.DataFrame(rows).sort_values("unique_id").reset_index(drop=True)
    ranks = table["seasonality_strength"].rank(method="first")
    table["strength_group"] = pd.qcut(ranks, q=3, labels=["Низкая", "Средняя", "Высокая"])
    return table


def data_summary(meta: pd.DataFrame, strength: pd.DataFrame) -> dict:
    return {
        "n_series": int(meta["unique_id"].nunique()),
        "n_obs": int(meta["n_obs"].sum()),
        "min_length": int(meta["n_obs"].min()),
        "median_length": float(meta["n_obs"].median()),
        "max_length": int(meta["n_obs"].max()),
        "seasonality_strength_mean": float(strength["seasonality_strength"].mean()),
        "acf_lag_12_mean": float(strength["acf_lag_12"].mean()),
        "acf_lag_12_share_gt_05": float((strength["acf_lag_12"] > 0.5).mean())
    }