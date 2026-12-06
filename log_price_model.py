"""
Log-price Multiple Linear Regression vs. the original Multiple Linear Regression.

Run from the project folder (next to toronto_housing_regression.py and the
Excel data file):   python log_price_model.py

Why: the original model underestimates expensive homes and can predict
unrealistic prices for cheap ones. Price is right-skewed, so this trains the
same model on log(price) and converts predictions back to dollars.
"""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import toronto_housing_regression as base


def metrics(name, y_true, pred):
    pct = (y_true - pred).abs() / y_true
    return {
        "model": name,
        "MAE": mean_absolute_error(y_true, pred),
        "RMSE": mean_squared_error(y_true, pred) ** 0.5,
        "R2": r2_score(y_true, pred),
        "median_pct_error": pct.median() * 100,
        "within_20pct": (pct <= 0.20).mean() * 100,
    }


def main():
    _, data = base.load_data()
    data = data[data[base.TARGET] > 0]
    X, y = data[base.ALL_FEATURES], data[base.TARGET]
    # Same split as the original script, so results are comparable.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=base.TEST_SIZE, random_state=base.RANDOM_STATE)

    mlr = base.build_mlr_model().fit(X_train, y_train)
    log_mlr = TransformedTargetRegressor(
        regressor=base.build_mlr_model(), func=np.log, inverse_func=np.exp
    ).fit(X_train, y_train)

    preds = {"Multiple LR": pd.Series(mlr.predict(X_test), index=y_test.index),
             "Multiple LR (log price)": pd.Series(log_mlr.predict(X_test),
                                                  index=y_test.index)}

    overall = pd.DataFrame([metrics(n, y_test, p) for n, p in preds.items()])
    print("\n=== Overall test results ===")
    print(overall.round(2).to_string(index=False))

    bands = pd.cut(y_test, base.PRICE_BANDS, labels=base.BAND_LABELS)
    rows = []
    for name, p in preds.items():
        resid = y_test - p
        g = pd.DataFrame({"band": bands, "resid": resid}).groupby(
            "band", observed=True)["resid"]
        rows.append(pd.DataFrame({
            "model": name, "homes": g.size(),
            "MAE": g.apply(lambda r: r.abs().mean()),
            "mean_residual": g.mean()}))
    by_band = pd.concat(rows).reset_index().rename(
        columns={"band": "price_range"})
    print("\n=== Error by price range (mean_residual > 0 = underestimate) ===")
    print(by_band.round(0).to_string(index=False))

    print("\nPredictions below $0 (original model):",
          int((preds["Multiple LR"] < 0).sum()),
          "| log model:", int((preds["Multiple LR (log price)"] < 0).sum()))

    base.OUTPUT_DIR.mkdir(exist_ok=True)
    overall.round(4).to_csv(base.OUTPUT_DIR / "log_price_comparison.csv",
                            index=False)
    by_band.round(0).to_csv(base.OUTPUT_DIR / "log_price_by_price_range.csv",
                            index=False)


if __name__ == "__main__":
    main()

