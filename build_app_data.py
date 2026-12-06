"""
Run locally (needs the private Excel file):   python build_app_data.py

Trains the log-price multiple linear regression and saves ONLY the model
coefficients and aggregate summary numbers to app_data.json, so the app can be
deployed without publishing the raw listings.
"""
import json

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import train_test_split

import toronto_housing_regression as base


def make_model():
    return TransformedTargetRegressor(
        regressor=base.build_mlr_model(), func=np.log, inverse_func=np.exp)


def main():
    _, data = base.load_data()
    data = data[data[base.TARGET] > 0]
    X, y = data[base.ALL_FEATURES], data[base.TARGET]

    # Same 70/30 split as the project, used to measure typical error.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=base.TEST_SIZE, random_state=base.RANDOM_STATE)
    check = make_model().fit(X_tr, y_tr)
    pct = (y_te - check.predict(X_te)).abs() / y_te

    final = make_model().fit(X, y)  # final model uses all listings
    pre = final.regressor_.named_steps["preprocessor"]
    reg = final.regressor_.named_steps["regression"]

    hist = {}
    for t in base.KEEP_TYPES:
        p = data.loc[data["type"] == t, base.TARGET]
        counts, edges = np.histogram(p[p <= p.quantile(0.99)], bins=40)
        hist[t] = {"counts": counts.tolist(), "edges": edges.tolist()}

    grp = data.groupby(["type", "bedrooms"])[base.TARGET].agg(["median", "size"])
    similar = {f"{t}|{int(b)}": {"median": float(r["median"]),
                                 "n": int(r["size"])}
               for (t, b), r in grp.iterrows()}

    out = {
        "types": base.KEEP_TYPES,
        "feature_names": list(pre.get_feature_names_out()),
        "coef": [float(c) for c in reg.coef_],
        "intercept": float(reg.intercept_),
        "log_price": True,
        "median_pct": float(pct.median()),
        "within_20": float((pct <= 0.20).mean()),
        "n_total": int(len(data)),
        "hist": hist,
        "similar": similar,
    }
    with open("app_data.json", "w") as f:
        json.dump(out, f)
    print("Saved app_data.json  | features:", out["feature_names"])
    print(f"median error {out['median_pct']*100:.1f}% | "
          f"within 20%: {out['within_20']*100:.1f}%")


if __name__ == "__main__":
    main()

    