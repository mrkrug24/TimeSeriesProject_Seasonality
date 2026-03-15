import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import acf
from src.data import SeriesData, ensure_dir
from src.models import GROUP_ORDER
from pathlib import Path

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", context="talk")


def plot_strength(strength: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.histplot(strength, x="seasonality_strength", bins=20, kde=True, color="#235789", ax=axes[0])
    axes[0].set_title("Распределение силы сезонности")
    axes[0].set_xlabel("Сила сезонности")
    axes[0].set_ylabel("Число рядов")
    sns.histplot(strength, x="acf_lag_12", bins=20, kde=True, color="#f18f01", ax=axes[1])
    axes[1].set_title("Распределение ACF на лаге 12")
    axes[1].set_xlabel("ACF(12)")
    axes[1].set_ylabel("Число рядов")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_data_overview(data: pd.DataFrame, strength: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    summary = (
        data.groupby("unique_id")
        .agg(n_obs=("y", "size"), mean_y=("y", "mean"), start_year=("ds", lambda x: x.min().year))
        .reset_index()
        .merge(strength[["unique_id", "seasonality_strength", "acf_lag_12", "strength_group"]], on="unique_id")
    )
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    sns.histplot(summary, x="n_obs", bins=20, color="#2a9d8f", ax=axes[0, 0])
    axes[0, 0].set_title("Распределение длин рядов")
    axes[0, 0].set_xlabel("Число наблюдений")
    sns.histplot(np.log1p(summary["mean_y"]), bins=20, color="#e76f51", ax=axes[0, 1])
    axes[0, 1].set_title("Распределение среднего уровня (log1p)")
    axes[0, 1].set_xlabel("log(1 + средний уровень ряда)")
    sns.scatterplot(data=summary, x="acf_lag_12", y="seasonality_strength", hue="strength_group", palette="viridis", ax=axes[1, 0])
    axes[1, 0].set_title("ACF(12) и сила сезонности")
    axes[1, 0].set_xlabel("ACF(12)")
    axes[1, 0].set_ylabel("Сила сезонности")
    sns.countplot(data=summary, x="strength_group", order=GROUP_ORDER, color="#457b9d", ax=axes[1, 1])
    axes[1, 1].set_title("Размер групп по силе сезонности")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("Число рядов")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_monthly(data: pd.DataFrame, observed: dict[str, int], strength: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    parts = []
    for unique_id, frame in data.groupby("unique_id", sort=True):
        frame = frame.sort_values("ds").iloc[: observed[unique_id]].copy()
        frame["month"] = frame["ds"].dt.month
        frame["y_norm"] = frame["y"] / max(frame["y"].mean(), 1.0)
        parts.append(frame[["unique_id", "month", "y_norm"]])
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.merge(strength[["unique_id", "strength_group"]], on="unique_id", how="left")
    profile = frame.groupby(["strength_group", "month"], observed=True, as_index=False)["y_norm"].mean().sort_values(["strength_group", "month"])
    fig, axis = plt.subplots(figsize=(14, 7))
    sns.lineplot(data=profile, x="month", y="y_norm", hue="strength_group", hue_order=GROUP_ORDER, marker="o", linewidth=2.8, palette="viridis", ax=axis)
    axis.set_title("Средний помесячный сезонный профиль по группам силы сезонности")
    axis.set_xlabel("Месяц года")
    axis.set_ylabel("Средний уровень / среднее по ряду")
    axis.set_xticks(range(1, 13))
    axis.legend(title="Группа")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_overall(overall: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    ordered = overall.sort_values("mase").reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(22, 9))
    palette = sns.color_palette("crest", n_colors=len(ordered))
    for axis, (metric, title) in zip(axes, [("smape", "sMAPE"), ("mase", "MASE"), ("rmse", "RMSE")], strict=True):
        sns.barplot(data=ordered, x=metric, y="model", hue="model", palette=palette, dodge=False, legend=False, ax=axis)
        axis.set_title(title)
        axis.set_xlabel(title)
        axis.set_ylabel("")
    fig.suptitle("Итоговое сравнение моделей на тестовом окне", y=1.02, fontsize=20)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_strength_heatmap(summary: pd.DataFrame, metric: str, path: Path) -> None:
    ensure_dir(path.parent)
    pivot = summary.pivot(index="model", columns="strength_group", values=metric)[GROUP_ORDER]
    fig, axis = plt.subplots(figsize=(11, 8))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu_r", cbar_kws={"label": metric.upper()}, ax=axis)
    axis.set_title(f"{metric.upper()} по группам силы сезонности")
    axis.set_xlabel("Группа силы сезонности")
    axis.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_horizon(horizon: pd.DataFrame, metric: str, models: list[str], path: Path) -> None:
    ensure_dir(path.parent)
    frame = horizon.loc[horizon["model"].isin(models)].copy()
    fig, axis = plt.subplots(figsize=(14, 7))
    sns.lineplot(data=frame, x="horizon", y=metric, hue="model", marker="o", linewidth=2.5, ax=axis)
    axis.set_title(f"{metric.upper()} по шагам горизонта")
    axis.set_xlabel("Шаг горизонта")
    axis.set_ylabel(metric.upper())
    axis.set_xticks(range(1, int(frame["horizon"].max()) + 1))
    axis.legend(title="Модель", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_horizon_blocks(summary: pd.DataFrame, metric: str, path: Path) -> None:
    ensure_dir(path.parent)
    pivot = summary.pivot(index="model", columns="horizon_block", values=metric)
    fig, axis = plt.subplots(figsize=(11, 8))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="mako_r", cbar_kws={"label": metric.upper()}, ax=axis)
    axis.set_title(f"{metric.upper()} по укрупненным блокам горизонта")
    axis.set_xlabel("Блок горизонта")
    axis.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_examples(series_dict: dict[str, SeriesData], example_ids: list[str], observed: dict[str, int], path: Path) -> None:
    ensure_dir(path.parent)
    fig, axes = plt.subplots(len(example_ids), 2, figsize=(16, 4.5 * len(example_ids)))
    if len(example_ids) == 1:
        axes = np.array([axes])
    for row, unique_id in enumerate(example_ids):
        series = series_dict[unique_id]
        length = observed[unique_id]
        history = series.y[:length]
        dates = pd.DatetimeIndex(series.ds[:length])
        window = min(120, len(history))
        axes[row, 0].plot(dates[-window:], history[-window:], color="#0f4c5c", linewidth=2)
        axes[row, 0].set_title(f"{unique_id}: фрагмент ряда")
        axes[row, 0].set_xlabel("")
        axes[row, 0].set_ylabel("y")
        values = acf(history, nlags=24, fft=False)
        axes[row, 1].bar(range(1, 25), values[1:25], color="#e36414")
        axes[row, 1].axhline(values[12], color="#5f0f40", linestyle="--", linewidth=2, label="Лаг 12")
        axes[row, 1].set_title(f"{unique_id}: ACF")
        axes[row, 1].set_xlabel("Лаг")
        axes[row, 1].set_ylabel("ACF")
        axes[row, 1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_forecasts(
    predictions: pd.DataFrame,
    series_dict: dict[str, SeriesData],
    observed: dict[str, int],
    example_ids: list[str],
    models: list[str],
    path: Path,
) -> None:
    ensure_dir(path.parent)
    fig, axes = plt.subplots(len(example_ids), 1, figsize=(15, 4.5 * len(example_ids)))
    if len(example_ids) == 1:
        axes = np.array([axes])
    colors = {
        "Факт": "#2a9d8f",
        "История": "#264653",
        models[0]: "#e76f51",
        models[1]: "#f4a261" if len(models) > 1 else "#e9c46a",
        models[-1]: "#457b9d",
    }
    for axis, unique_id in zip(axes, example_ids, strict=True):
        series = series_dict[unique_id]
        length = observed[unique_id]
        dates = pd.DatetimeIndex(series.ds)
        values = series.y
        start = max(0, length - 60)
        axis.plot(dates[start:length], values[start:length], label="История", color=colors["История"], linewidth=2.5)
        axis.plot(dates[length : length + 24], values[length : length + 24], label="Факт", color=colors["Факт"], linewidth=2.5)
        for model_name in models:
            frame = predictions.loc[(predictions["unique_id"] == unique_id) & (predictions["model"] == model_name)].sort_values("horizon")
            axis.plot(frame["ds"], frame["y_pred"], label=model_name, linewidth=2.0, marker="o", color=colors.get(model_name))
        axis.set_title(f"{unique_id}: прогноз на тестовом горизонте")
        axis.set_xlabel("")
        axis.set_ylabel("y")
        axis.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_importance(importance: pd.DataFrame, models: list[str], path: Path) -> None:
    ensure_dir(path.parent)
    parts = []
    for model_name in models:
        frame = importance.loc[importance["model"] == model_name].sort_values("importance", ascending=False).head(10).sort_values("importance")
        parts.append(frame)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    for axis, frame, model_name in zip(axes, parts, models, strict=True):
        sns.barplot(data=frame, x="importance", y="feature", color="#457b9d", ax=axis)
        axis.set_title(model_name)
        axis.set_xlabel("Важность")
        axis.set_ylabel("")
    fig.suptitle("Топ признаков в CatBoost-конфигурациях", y=1.02, fontsize=20)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_boxplot(per_series: pd.DataFrame, metric: str, path: Path) -> None:
    ensure_dir(path.parent)
    order = per_series.groupby("model", as_index=False)[metric].mean().sort_values(metric)["model"].tolist()
    fig, axis = plt.subplots(figsize=(14, 8))
    sns.boxplot(data=per_series, x=metric, y="model", order=order, color="#a8dadc", showfliers=False, ax=axis)
    axis.set_title(f"Распределение {metric.upper()} по рядам")
    axis.set_xlabel(metric.upper())
    axis.set_ylabel("")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_calendar_gain(points: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    fig, axis = plt.subplots(figsize=(12, 7))
    sns.scatterplot(data=points, x="seasonality_strength", y="calendar_gain_mase", hue="strength_group", palette="viridis", alpha=0.7, ax=axis)
    sns.regplot(data=points, x="seasonality_strength", y="calendar_gain_mase", scatter=False, color="#1d3557", ax=axis)
    axis.axhline(0.0, color="black", linestyle="--", linewidth=1.5)
    axis.set_title("Выигрыш календарных признаков относительно простых лагов")
    axis.set_xlabel("Сила сезонности ряда")
    axis.set_ylabel("MASE(Лаги) - MASE(Лаги + календарь)")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)