import gc
import pandas as pd
from config import *
from src.data import *
from src.models import *
from src.plots import *


def main():
    ensure_dirs([RESULTS, FIGURES, TABLES])

    data, meta = load_data(DATASET_URL, RAW_ZIP, RAW_TS, DATA_CSV, META_CSV)
    series_dict = make_series_dict(data)
    split = make_split(series_dict, VALIDATION_HORIZON, HORIZON)

    valid_observed = observed_lengths(split, "validation")
    test_observed = observed_lengths(split, "test")
    valid_scales = scale_map(series_dict, valid_observed)
    test_scales = scale_map(series_dict, test_observed)
    test_mase_scales = mase_scale_map(series_dict, test_observed, SEASON_LENGTH)

    strength = strength_table(series_dict, test_observed, SEASON_LENGTH)
    summary = data_summary(meta, strength)

    test_predictions = [run_baselines(series_dict, test_observed, HORIZON, SEASON_LENGTH, FREQ)]
    importance_parts = []

    for feature_set in FEATURE_SETS:
        categorical = cat_columns(feature_set)

        valid_train = make_train_frame(
            series_dict, valid_observed, valid_scales, feature_set,
            BASE_LAGS, SEASONAL_LAGS, HORIZON, SEASON_LENGTH, FOURIER_ORDER
        )

        valid_frame = make_test_frame(
            series_dict, valid_observed, valid_scales, feature_set,
            BASE_LAGS, SEASONAL_LAGS, HORIZON, SEASON_LENGTH, FOURIER_ORDER
        )

        cast_categories(valid_train, categorical)
        cast_categories(valid_frame, categorical)

        valid_model, columns = fit_validation_model(valid_train, valid_frame, categorical, CATBOOST_PARAMS)
        iterations = best_iteration(valid_model, CATBOOST_PARAMS["iterations"])

        part = feature_importance(valid_model)
        part["model"] = feature_set["label"]
        importance_parts.append(part)

        train_frame = make_train_frame(
            series_dict, test_observed, test_scales, feature_set,
            BASE_LAGS, SEASONAL_LAGS, HORIZON, SEASON_LENGTH, FOURIER_ORDER
        )

        test_frame = make_test_frame(
            series_dict, test_observed, test_scales, feature_set,
            BASE_LAGS, SEASONAL_LAGS, HORIZON, SEASON_LENGTH, FOURIER_ORDER
        )

        cast_categories(train_frame, categorical)
        cast_categories(test_frame, categorical)

        model = refit_model(train_frame, feature_columns(train_frame), categorical, CATBOOST_PARAMS, iterations)
        test_predictions.append(prediction_frame(feature_set["label"], test_frame, model.predict(test_frame[columns])))

        del valid_train
        del valid_frame
        del train_frame
        del test_frame
        del valid_model
        del model

        gc.collect()

    predictions = pd.concat(test_predictions, ignore_index=True)
    overall, per_series, horizon = evaluate(predictions, test_mase_scales)
    per_series_strength, strength_summary = by_strength(per_series, strength)
    blocks = horizon_blocks(horizon)
    gain_points, gain_summary = calendar_gain(per_series_strength)
    cmp = comparison(overall)
    examples = example_series(strength)
    importance = pd.concat(importance_parts, ignore_index=True)

    pd.DataFrame(
        {
            "metric": [
                "Число рядов",
                "Число наблюдений",
                "Минимальная длина",
                "Медианная длина",
                "Максимальная длина",
                "Средняя сила сезонности",
                "Средний ACF(12)",
                "Доля рядов с ACF(12) > 0.5"
            ],
            "value": [
                summary["n_series"],
                summary["n_obs"],
                summary["min_length"],
                summary["median_length"],
                summary["max_length"],
                summary["seasonality_strength_mean"],
                summary["acf_lag_12_mean"],
                summary["acf_lag_12_share_gt_05"]
            ]
        }
    ).to_csv(TABLES / "data_summary.csv", index=False)

    strength.to_csv(TABLES / "strength.csv", index=False)
    overall.to_csv(TABLES / "overall.csv", index=False)
    per_series.to_csv(TABLES / "by_series.csv", index=False)
    strength_summary.to_csv(TABLES / "by_strength.csv", index=False)
    horizon.to_csv(TABLES / "by_horizon.csv", index=False)
    blocks.to_csv(TABLES / "horizon_blocks.csv", index=False)
    cmp.to_csv(TABLES / "comparison.csv", index=False)
    gain_summary.to_csv(TABLES / "calendar_gain.csv", index=False)
    importance.to_csv(TABLES / "importance.csv", index=False)

    plot_data_overview(data, strength, FIGURES / "data.png")
    plot_strength(strength, FIGURES / "strength.png")
    plot_monthly(data, test_observed, strength, FIGURES / "monthly.png")
    plot_overall(overall, FIGURES / "overall.png")
    plot_strength_heatmap(strength_summary, "mase", FIGURES / "strength_heatmap.png")

    best_catboost = overall.loc[overall["model"].isin([item["label"] for item in FEATURE_SETS])].sort_values("mase").iloc[0]["model"]
    selected = ["SeasonalNaive", "Лаги", "Лаги + сезонные лаги", "Лаги + календарь", "Лаги + Fourier"]
    if best_catboost not in selected:
        selected.append(best_catboost)

    plot_horizon(horizon, "mase", selected, FIGURES / "horizon_mase.png")
    plot_horizon(horizon, "smape", selected, FIGURES / "horizon_smape.png")
    plot_horizon_blocks(blocks, "mase", FIGURES / "horizon_blocks.png")
    plot_boxplot(per_series, "mase", FIGURES / "boxplot.png")
    plot_calendar_gain(gain_points, FIGURES / "calendar_gain.png")
    plot_examples(series_dict, examples["unique_id"].tolist(), test_observed, FIGURES / "examples_acf.png")

    plot_forecasts(
        predictions,
        series_dict,
        test_observed,
        examples["unique_id"].tolist(),
        ["SeasonalNaive", "Лаги", best_catboost],
        FIGURES / "examples_forecast.png"
    )

    plot_importance(importance, ["Лаги", "Лаги + сезонные лаги", "Лаги + Fourier", "Лаги + календарь"], FIGURES / "importance.png")


if __name__ == "__main__":
    main()