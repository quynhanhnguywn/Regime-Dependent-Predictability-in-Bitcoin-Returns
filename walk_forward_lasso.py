import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor


def fit_lasso(X, y, folds=5):
    n_folds = min(folds, len(X) - 1)
    if n_folds < 2:
        raise ValueError("Not enough observations for time-series cross validation")
    model = make_pipeline(
        StandardScaler(),
        LassoCV(cv=TimeSeriesSplit(n_splits=n_folds),
                max_iter=30000, n_jobs=-1, random_state=0),
    )
    model.fit(X, y)
    return model

def evaluate(frame, label):
    if frame.empty:
        return None
    actual = frame["actual_return"].to_numpy()
    result = {"group": label, "n": len(frame),
              "fallback_n": int(frame["fallback"].sum())}
    # Consistent zero-return benchmark; avoid dividing by zero for pathological groups.
    benchmark_mse = np.mean(actual ** 2)
    for name in ("pooled", "regime"):
        predicted = frame[f"{name}_prediction"].to_numpy()
        mse = mean_squared_error(actual, predicted)
        result[f"{name}_mae"] = mean_absolute_error(actual, predicted)
        result[f"{name}_rmse"] = np.sqrt(mse)
        result[f"mse_{name}_compared_to_benchmark"] = (1 - mse / benchmark_mse) if benchmark_mse > 0 else np.nan
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "Data/bitcoin_forecasting_data.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "lasso_results")
    parser.add_argument("--vol-window", type=int, default=100)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--refit-every", type=int, default=20,
                        help="Refit both models and rerun PELT every N forecast origins")
    parser.add_argument("--min-regime-obs", type=int, default=60)
    parser.add_argument("--min-segment-length", type=int, default=20)
    parser.add_argument("--penalty-factor", type=float, default=3.0)
    args = parser.parse_args()

    if not 0 < args.train_fraction < 1 or args.refit_every < 1:
        parser.error("train-fraction must be between 0 and 1, and refit-every must be >= 1")
    if args.min_regime_obs < 10 or args.min_segment_length < 2:
        parser.error("min-regime-obs must be >= 10 and min-segment-length >= 2")
    if not args.data.exists():
        parser.error(f"Missing dataset: {args.data}")

    df = pd.read_csv(args.data, parse_dates=["observation_date"])
    df = df.sort_values("observation_date").set_index("observation_date")
    if df.index.has_duplicates:
        raise ValueError("Duplicate observation_date values")
    vol_col = f"Volatility_{args.vol_window}_days"
    if vol_col not in df.columns or "target_next_day_return" not in df.columns:
        raise ValueError(f"CSV must contain {vol_col} and target_next_day_return")
    X = df.drop(columns=["Log return","Close","target_next_day_return", "rate_observation_date", "rate_available_date", "origin_date", "target_date"])
    y = df["target_next_day_return"]
    vol = df[vol_col].clip(lower=1e-15)
    first_test = int(len(df) * args.train_fraction)
    if first_test < args.min_regime_obs + 2 or first_test >= len(df):
        raise ValueError("Initial training window is too short or has no test observations")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Rows: {len(df)} | Test origins: {len(df)-first_test} | Features: {len(X.columns)}")
    print(f"Volatility: {vol_col} | Refit interval: {args.refit_every}")

    records = []
    pooled_model = regime_model = None
    detected_breaks = []
    latest_start = 0
    fitted_at = None
    fallback = False
    for step, i in enumerate(range(first_test, len(df))):
        if step % args.refit_every == 0:
            historical_X, historical_y = X.iloc[:i], y.iloc[:i]
            pooled_model = fit_lasso(historical_X, historical_y)

            # PELT may see volatility at date i; vol[i] is based on returns known at i.
            # Its final segment is inferred retrospectively only up through i.
            signal = np.log(vol.iloc[:i+1]).to_numpy().reshape(-1, 1)
            algo = rpt.Pelt(model="rbf", min_size=args.min_segment_length)
            algo.fit(signal)
            detected_breaks = algo.predict(pen=args.penalty_factor * np.log(len(signal)))[:-1]
            latest_start = detected_breaks[-1] if detected_breaks else 0

            # Fit on labeled rows of the latest detected regime only, excluding
            # the unlabeled current origin i.
            regime_X = X.iloc[latest_start:i]
            regime_y = y.iloc[latest_start:i]
            fallback = len(regime_X) < args.min_regime_obs
            regime_model = pooled_model if fallback else fit_lasso(regime_X, regime_y)

            fitted_at = df.index[i]

        x_now = X.iloc[[i]]
        pooled_pred = float(pooled_model.predict(x_now)[0])
        regime_pred = float(regime_model.predict(x_now)[0])
        actual = float(y.iloc[i])
        records.append({
            "origin_date": df.index[i],
            "last_refit_date": fitted_at,
            "actual_return": actual,
            "pooled_prediction": pooled_pred,
            "regime_prediction": regime_pred,
            "pooled_squared_error": (actual - pooled_pred)**2,
            "regime_squared_error": (actual - regime_pred)**2,
            "squared_loss_diff": (actual - pooled_pred)**2 - (actual - regime_pred)**2,
            "pooled_abs_error": abs(actual-pooled_pred),
            "regime_abs_error": abs(actual-regime_pred),
            "regime_start_date": df.index[latest_start],
            "latest_detected_break": df.index[latest_start] if latest_start else pd.NaT,
            "regime_train_n": i-latest_start if step % args.refit_every == 0 else np.nan,
            "n_detected_breaks": len(detected_breaks),
            "fallback": fallback,
        })
        if step % 50 == 0 or i == len(df)-1:
            print(f"Forecast {step+1}/{len(df)-first_test}: {df.index[i].date()} | regime start {df.index[latest_start].date()} | fallback={fallback}")

    preds = pd.DataFrame(records)
    rows = []
    for label, data in [
        ("overall", preds),
    ]:
        result = evaluate(data, label)
        if result is not None:
            rows.append(result)
    for start_date, data in preds.groupby("regime_start_date", sort=True):
        result = evaluate(data, f"regime_start_{start_date.date()}")
        if result is not None:
            rows.append(result)

    summary = pd.DataFrame(rows)
    pred_path = args.output / "walk_forward_predictions.csv"
    summary_path = args.output / "performance_summary.csv"
    preds.to_csv(pred_path, index=False)
    summary.to_csv(summary_path, index=False)
    print("\n", summary.to_string(index=False))
    print(f"\nSaved: {pred_path}\nSaved: {summary_path}")
if __name__ == "__main__":
    main()
