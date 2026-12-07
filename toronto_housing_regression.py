"""
IMCS 3010U - Integrated Application Project I
Toronto Housing Price Prediction: Simple vs. Multiple Linear Regression

What this script does
---------------------
1. Loads the cleaned Toronto listings and keeps the four main property types.
2. Splits the data once (70% training / 30% testing) so every model is
   trained and tested on exactly the same listings.
3. Fits three models:
     - Baseline:  predicts the average training price for every home
     - Simple linear regression (SLR):    price ~ bedrooms
     - Multiple linear regression (MLR):  price ~ bedrooms + bathrooms
                                          + sqft_avg + parking + property type
4. Evaluates each model on the test set (MAE, RMSE, R², adjusted R²).
5. Breaks the errors down by price range and property type, and runs a few
   data diagnostics used in the report's discussion.
6. Saves every table (CSV), figure (PNG) and a text summary to results/.

How to run
----------
    python toronto_housing_regression.py

The data file Toronto_Housing_Data_Clean_Final.xlsx must be in the same
folder as this script.
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # save figures to files without opening windows
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# Settings
# ============================================================

DATA_FILE = Path("Toronto_Housing_Data_Clean_Final.xlsx")
OUTPUT_DIR = Path("results")

TARGET = "final_price"
NUMERIC_FEATURES = ["bedrooms", "bathrooms", "sqft_avg", "parking"]
CATEGORICAL_FEATURES = ["type"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# The four main property types (about 95% of listings). The other 13 types
# are small groups (503 listings in total), so they are left out.
KEEP_TYPES = ["Condo Apt", "Condo Townhouse", "Detached", "Semi-Detached"]

TEST_SIZE = 0.30
RANDOM_STATE = 42

PRICE_BANDS = [0, 500_000, 1_000_000, 2_000_000, 3_000_000, np.inf]
BAND_LABELS = ["Under $500K", "$500K-1M", "$1M-2M", "$2M-3M", "Over $3M"]

# Figure colours (one colour per model, used the same way in every figure)
COLOURS = {
    "Baseline": "#9e9e9e",
    "Simple LR": "#257de0",
    "Multiple LR": "#f47230",
}
TEXT_GREY = "#666666"
GRID_GREY = "#e6e6e6"


# ============================================================
# Helpers
# ============================================================

def dollars(value, _position=None):
    """Format a number as $K or $M for axis labels."""
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:.1f}M"
    return f"${value / 1_000:.0f}K"


def style_axes(ax):
    """Light grid, no top/right frame, grey tick labels."""
    ax.grid(True, color=GRID_GREY, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=TEXT_GREY)


def save_figure(fig, filename):
    fig.savefig(OUTPUT_DIR / filename, dpi=200, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)


# ============================================================
# 1. Load and filter the data
# ============================================================

def load_data():
    raw = pd.read_excel(DATA_FILE)

    data = raw[raw["type"].isin(KEEP_TYPES)].copy()
    data = data.dropna(subset=ALL_FEATURES + [TARGET])

    print(f"Rows in dataset:                 {len(raw):,}")
    print(f"Rows kept (4 main types):        {len(data):,}")
    print(f"Rows removed (other 13 types):   {len(raw) - len(data):,}")
    return raw, data


# ============================================================
# 2. Models
# ============================================================

def build_mlr_model():
    """
    Multiple linear regression with one-hot encoded property type.

    The four numeric columns pass through unchanged. The text column 'type'
    becomes 0/1 dummy columns. drop="first" removes one category (the
    reference) to avoid the dummy variable trap. Categories are sorted
    alphabetically, so Condo Apt is the reference: every property-type
    coefficient is the price difference compared with a condo apartment
    that has the same bedrooms, bathrooms, size and parking.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("property_type",
             OneHotEncoder(drop="first", sparse_output=False),
             CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regression", LinearRegression()),
    ])


def evaluate(name, y_train, train_pred, y_test, test_pred, n_predictors):
    """Test-set error metrics plus training R² and adjusted R²."""
    n = len(y_train)
    train_r2 = r2_score(y_train, train_pred)

    if n_predictors > 0:
        adjusted_r2 = 1 - (1 - train_r2) * (n - 1) / (n - n_predictors - 1)
    else:
        adjusted_r2 = np.nan

    pct_error = np.abs(y_test - test_pred) / y_test

    return {
        "model": name,
        "predictors_after_encoding": n_predictors,
        "test_MAE": mean_absolute_error(y_test, test_pred),
        "test_RMSE": np.sqrt(mean_squared_error(y_test, test_pred)),
        "test_R2": r2_score(y_test, test_pred),
        "train_R2": train_r2,
        "adjusted_R2_train": adjusted_r2,
        "median_abs_error": np.median(np.abs(y_test - test_pred)),
        "median_pct_error": np.median(pct_error) * 100,
        "pct_within_10pct": (pct_error <= 0.10).mean() * 100,
        "pct_within_20pct": (pct_error <= 0.20).mean() * 100,
        "highest_prediction": np.max(test_pred),
    }


# ============================================================
# 3. Error breakdowns and data diagnostics
# ============================================================

def error_by_price_range(predictions):
    """MAE and average residual (actual - predicted) in each price range."""
    bands = pd.cut(predictions["actual_price"], PRICE_BANDS,
                   labels=BAND_LABELS)
    rows = []
    for model in ["Simple LR", "Multiple LR"]:
        residual = predictions["actual_price"] - predictions[model]
        grouped = pd.DataFrame({"band": bands, "residual": residual}) \
            .groupby("band", observed=True)["residual"]
        table = pd.DataFrame({
            "model": model,
            "homes": grouped.size(),
            "MAE": grouped.apply(lambda r: r.abs().mean()),
            "mean_residual": grouped.mean(),
        })
        rows.append(table)
    return pd.concat(rows).reset_index().rename(columns={"band": "price_range"})


def error_by_type(predictions):
    residual = predictions["actual_price"] - predictions["Multiple LR"]
    pct = residual.abs() / predictions["actual_price"]
    frame = pd.DataFrame({"type": predictions["type"],
                          "abs_error": residual.abs(), "pct": pct})
    table = frame.groupby("type").agg(
        homes=("abs_error", "size"),
        MAE=("abs_error", "mean"),
        median_pct_error=("pct", lambda p: p.median() * 100),
    )
    return table.reset_index().sort_values("homes", ascending=False)


def identical_listings(data):
    """
    Find the largest group of listings whose five model inputs are
    identical. Any model built on these inputs must give all of them the
    same prediction, so the spread of their prices is error that no
    model using these columns can remove.
    """
    sizes = data.groupby(ALL_FEATURES).size().sort_values(ascending=False)
    combo = dict(zip(ALL_FEATURES, sizes.index[0]))

    mask = np.ones(len(data), dtype=bool)
    for column, value in combo.items():
        mask &= (data[column] == value).to_numpy()
    prices = data.loc[mask, TARGET]
    size_range = data.loc[mask, "sqft"].mode()[0]  # e.g. "600–699 sq. ft."

    summary = {
        **combo,
        "sqft_range": size_range,
        "listings": len(prices),
        "min_price": prices.min(),
        "p10_price": prices.quantile(0.10),
        "median_price": prices.median(),
        "p90_price": prices.quantile(0.90),
        "max_price": prices.max(),
    }
    return summary, prices


def diagnostics(data):
    """Small tables that help explain the coefficient signs."""
    # Bedrooms at a fixed size: 1,000-1,199 sq ft listings only
    fixed_size = data[data["sqft_avg"] == 1099.5]
    bedrooms_fixed_size = fixed_size.groupby("bedrooms")[TARGET] \
        .agg(listings="size", median_price="median").reset_index()

    # Condo apartments: price per square foot by number of parking spots
    condos = data[data["type"] == "Condo Apt"].copy()
    condos["price_per_sqft"] = condos[TARGET] / condos["sqft_avg"]
    condo_parking = condos.groupby("parking").agg(
        listings=("price_per_sqft", "size"),
        median_price_per_sqft=("price_per_sqft", "median"),
        median_price=(TARGET, "median"),
    ).reset_index()
    condo_parking = condo_parking[condo_parking["listings"] >= 10]

    # Location: MLS number prefix (C = central, E = east, W = west Toronto)
    located = data.copy()
    located["mls_area"] = located["mls"].astype(str).str[0]
    located["price_per_sqft"] = located[TARGET] / located["sqft_avg"]
    area = located.groupby("mls_area").agg(
        listings=("price_per_sqft", "size"),
        median_price_per_sqft=("price_per_sqft", "median"),
        average_parking=("parking", "mean"),
    ).reset_index()
    area = area[area["listings"] >= 50]

    return bedrooms_fixed_size, condo_parking, area


# ============================================================
# 4. Figures
# ============================================================

def plot_price_distribution(data):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    prices = data[TARGET]
    ax.hist(prices.clip(upper=4_000_000), bins=80, color=COLOURS["Simple LR"],
            edgecolor="white", linewidth=0.4)
    median = prices.median()
    ax.axvline(median, color="#191919", linewidth=1.5, linestyle="--")
    ax.text(median + 60_000, ax.get_ylim()[1] * 0.92,
            f"Median ${median / 1000:,.0f}K", fontsize=10)
    ax.xaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_xlabel(r"Final sale price (prices above \$4M are grouped at \$4M)")
    ax.set_ylabel("Number of listings")
    ax.set_title(f"Distribution of final sale prices ({len(prices):,} listings)",
                 loc="left", fontweight="bold")
    style_axes(ax)
    save_figure(fig, "fig1_price_distribution.png")


def plot_slr_fit(X_test, y_test, slr):
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.scatter(X_test["bedrooms"], y_test, s=14, alpha=0.25,
               color=COLOURS["Simple LR"], edgecolors="none",
               label="Actual test listings")
    x_line = np.linspace(X_test["bedrooms"].min(), X_test["bedrooms"].max(), 100)
    y_line = slr.intercept_ + slr.coef_[0] * x_line
    ax.plot(x_line, y_line, color="#191919", linewidth=2.2,
            label="Regression line")
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_xlabel("Number of bedrooms")
    ax.set_ylabel("Final sale price")
    r2 = r2_score(y_test, slr.predict(X_test[["bedrooms"]]))
    ax.set_title(f"Simple linear regression: bedrooms vs. final price "
                 f"(test R² = {r2:.3f})", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    style_axes(ax)
    save_figure(fig, "fig2_slr_fit.png")


def plot_mlr_actual_vs_predicted(y_test, mlr_pred):
    fig, ax = plt.subplots(figsize=(8, 7))
    upper = max(y_test.max(), mlr_pred.max()) * 1.03
    ax.plot([0, upper], [0, upper], color=TEXT_GREY, linewidth=1.3,
            linestyle="--", label="Perfect prediction")
    ax.scatter(y_test, mlr_pred, s=14, alpha=0.3, color=COLOURS["Multiple LR"],
               edgecolors="none", label="Test listings")
    ax.axhline(mlr_pred.max(), color=COLOURS["Multiple LR"], linewidth=1)
    ax.text(upper * 0.98, mlr_pred.max() + upper * 0.015,
            f"Highest prediction: ${mlr_pred.max() / 1e6:.2f}M",
            ha="right", fontsize=9.5)
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.xaxis.set_major_formatter(FuncFormatter(dollars))
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_xlabel("Actual final price")
    ax.set_ylabel("Predicted final price")
    r2 = r2_score(y_test, mlr_pred)
    ax.set_title(f"Multiple linear regression: actual vs. predicted "
                 f"(test R² = {r2:.3f})", loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    style_axes(ax)
    save_figure(fig, "fig3_mlr_actual_vs_predicted.png")


def plot_model_comparison(comparison):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    metrics = [("test_MAE", "MAE"), ("test_RMSE", "RMSE")]
    width = 0.26
    x = np.arange(len(metrics))
    for i, row in enumerate(comparison.itertuples()):
        values = [getattr(row, column) for column, _ in metrics]
        bars = ax.bar(x + (i - 1) * (width + 0.02), values, width,
                      color=COLOURS[row.model], label=row.model)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 8_000,
                    f"${bar.get_height() / 1000:,.0f}K",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [label for _, label in metrics])
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_ylabel("Test error (lower is better)")
    ax.set_title("Test error by model", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    style_axes(ax)
    ax.grid(False, axis="x")
    save_figure(fig, "fig4_model_comparison.png")


def plot_error_by_price_range(band_table):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    width = 0.38
    x = np.arange(len(BAND_LABELS))
    for i, model in enumerate(["Simple LR", "Multiple LR"]):
        part = band_table[band_table["model"] == model] \
            .set_index("price_range").reindex(BAND_LABELS)
        bars = ax.bar(x + (i - 0.5) * (width + 0.02), part["MAE"], width,
                      color=COLOURS[model], label=model)
        for bar in bars:
            value = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, value + 25_000,
                    dollars(value) if value < 1e6 else f"${value / 1e6:.2f}M",
                    ha="center", va="bottom", fontsize=8.5)
    homes = band_table[band_table["model"] == "Multiple LR"] \
        .set_index("price_range").reindex(BAND_LABELS)["homes"]
    ax.set_xticks(x, [f"{label}\n({n:,} homes)"
                      for label, n in zip(BAND_LABELS, homes)])
    ax.yaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_xlabel("Actual final price range (test set)")
    ax.set_ylabel("Mean absolute error")
    ax.set_title("Average error by price range (lower is better)",
                 loc="left", fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    style_axes(ax)
    ax.grid(False, axis="x")
    save_figure(fig, "fig5_error_by_price_range.png")


def plot_identical_listings(summary, prices):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    counts, _, _ = ax.hist(prices, bins=40, color=COLOURS["Simple LR"],
                           edgecolor="white", linewidth=0.4)
    ax.set_ylim(0, counts.max() * 1.3)  # leave room for the labels
    for value, label in [(summary["p10_price"], "10th percentile"),
                         (summary["median_price"], "Median"),
                         (summary["p90_price"], "90th percentile")]:
        ax.axvline(value, color="#191919", linewidth=1.2, linestyle="--")
        ax.text(value, counts.max() * 1.27, f" {label}\n ${value / 1000:,.0f}K",
                fontsize=8.5, va="top")
    ax.xaxis.set_major_formatter(FuncFormatter(dollars))
    ax.set_xlabel("Final sale price")
    ax.set_ylabel("Number of listings")
    ax.set_title(
        f"{summary['listings']} listings with identical model inputs\n"
        f"{summary['type']}, {summary['bedrooms']} bed, "
        f"{summary['bathrooms']} bath, {summary['sqft_range']}, "
        f"{summary['parking']} parking",
        loc="left", fontweight="bold")
    style_axes(ax)
    save_figure(fig, "fig6_identical_listings.png")


# ============================================================
# 5. Main workflow
# ============================================================

def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # ---- Load data and split once (shared by every model) ----
    raw, data = load_data()
    X = data[ALL_FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    print(f"Training rows: {len(X_train):,}   Testing rows: {len(X_test):,}\n")

    # ---- Baseline: always predict the average training price ----
    baseline_value = y_train.mean()
    baseline_train = np.full(len(y_train), baseline_value)
    baseline_test = np.full(len(y_test), baseline_value)

    # ---- Simple linear regression: price ~ bedrooms ----
    slr = LinearRegression().fit(X_train[["bedrooms"]], y_train)
    slr_train = slr.predict(X_train[["bedrooms"]])
    slr_test = slr.predict(X_test[["bedrooms"]])

    # ---- Multiple linear regression: all five predictors ----
    mlr = build_mlr_model().fit(X_train, y_train)
    mlr_train = mlr.predict(X_train)
    mlr_test = mlr.predict(X_test)
    feature_names = list(mlr.named_steps["preprocessor"].get_feature_names_out())
    encoder = mlr.named_steps["preprocessor"].named_transformers_["property_type"]
    reference_type = encoder.categories_[0][encoder.drop_idx_[0]]

    # ---- Evaluation ----
    comparison = pd.DataFrame([
        evaluate("Baseline", y_train, baseline_train, y_test, baseline_test, 0),
        evaluate("Simple LR", y_train, slr_train, y_test, slr_test, 1),
        evaluate("Multiple LR", y_train, mlr_train, y_test, mlr_test,
                 len(feature_names)),
    ])
    comparison.round(4).to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    # ---- Coefficients ----
    slr_coefficients = pd.DataFrame({
        "term": ["intercept", "bedrooms"],
        "coefficient": [slr.intercept_, slr.coef_[0]],
    })
    slr_coefficients.to_csv(OUTPUT_DIR / "slr_coefficients.csv", index=False)

    regression = mlr.named_steps["regression"]
    mlr_coefficients = pd.DataFrame({
        "term": ["intercept"] + feature_names,
        "coefficient": [regression.intercept_] + list(regression.coef_),
    })
    mlr_coefficients.to_csv(OUTPUT_DIR / "mlr_coefficients.csv", index=False)

    # ---- Test-set predictions ----
    predictions = X_test.copy()
    predictions["actual_price"] = y_test.values
    predictions["Baseline"] = baseline_test
    predictions["Simple LR"] = slr_test
    predictions["Multiple LR"] = mlr_test
    predictions.round(2).to_csv(OUTPUT_DIR / "test_predictions.csv",
                                index=False)

    # ---- Error breakdowns ----
    band_table = error_by_price_range(predictions)
    band_table.round(0).to_csv(OUTPUT_DIR / "error_by_price_range.csv",
                               index=False)
    type_table = error_by_type(predictions)
    type_table.round(1).to_csv(OUTPUT_DIR / "error_by_property_type.csv",
                               index=False)

    # ---- One-hot encoding example (first five listings) ----
    sample = X.head(5)
    encoded = pd.DataFrame(mlr.named_steps["preprocessor"].transform(sample),
                           columns=feature_names, index=sample.index)
    encoded.to_csv(OUTPUT_DIR / "one_hot_encoding_example.csv", index=False)

    # ---- Data diagnostics (used in the discussion) ----
    identical_summary, identical_prices = identical_listings(data)
    pd.DataFrame([identical_summary]).to_csv(
        OUTPUT_DIR / "identical_listings_summary.csv", index=False)
    bedrooms_fixed_size, condo_parking, area = diagnostics(data)
    bedrooms_fixed_size.to_csv(OUTPUT_DIR / "bedrooms_at_fixed_size.csv",
                               index=False)
    condo_parking.round(1).to_csv(OUTPUT_DIR / "condo_price_per_sqft_by_parking.csv",
                                  index=False)
    area.round(2).to_csv(OUTPUT_DIR / "price_per_sqft_by_mls_area.csv",
                         index=False)
    type_counts = raw["type"].value_counts().rename_axis("type") \
        .reset_index(name="listings")
    type_counts["kept"] = type_counts["type"].isin(KEEP_TYPES)
    type_counts.to_csv(OUTPUT_DIR / "property_type_counts.csv", index=False)
    data[NUMERIC_FEATURES + [TARGET]].describe().round(1) \
        .to_csv(OUTPUT_DIR / "summary_statistics.csv")

    # ---- Figures ----
    plot_price_distribution(data)
    plot_slr_fit(X_test, y_test, slr)
    plot_mlr_actual_vs_predicted(y_test, mlr_test)
    plot_model_comparison(comparison)
    plot_error_by_price_range(band_table)
    plot_identical_listings(identical_summary, identical_prices)

    # ---- Written summary ----
    lines = [
        "IMCS 3010U - Toronto Housing Price Prediction",
        "Simple vs. Multiple Linear Regression",
        "=" * 60,
        f"Property types: {', '.join(KEEP_TYPES)}",
        f"Listings used: {len(data):,} of {len(raw):,}",
        f"Train/test split: {1 - TEST_SIZE:.0%} / {TEST_SIZE:.0%} "
        f"(random_state={RANDOM_STATE})",
        f"Training rows: {len(X_train):,}   Testing rows: {len(X_test):,}",
        "",
        "MODEL PERFORMANCE (test set)",
        "-" * 60,
    ]
    for row in comparison.itertuples():
        lines.append(
            f"{row.model:<12} MAE ${row.test_MAE:>10,.0f}   "
            f"RMSE ${row.test_RMSE:>10,.0f}   R² {row.test_R2:>7.4f}   "
            f"Adj. R² (train) {row.adjusted_R2_train:>7.4f}")
    lines += [
        "",
        "SIMPLE LINEAR REGRESSION",
        "-" * 60,
        f"Predicted price = ${slr.intercept_:,.2f} "
        f"+ ${slr.coef_[0]:,.2f} x Bedrooms",
        "",
        "MULTIPLE LINEAR REGRESSION",
        "-" * 60,
        f"Reference property type: {reference_type}",
        f"Intercept: ${regression.intercept_:,.2f}",
    ]
    for name, value in zip(feature_names, regression.coef_):
        lines.append(f"  {name:<22} {value:>+14,.2f}")
    lines += [
        "",
        "ERROR BY PRICE RANGE (Multiple LR)",
        "-" * 60,
    ]
    for row in band_table[band_table["model"] == "Multiple LR"].itertuples():
        lines.append(f"{row.price_range:<12} homes {row.homes:>5,}   "
                     f"MAE ${row.MAE:>12,.0f}   "
                     f"mean residual ${row.mean_residual:>+12,.0f}")
    lines += [
        "",
        "IDENTICAL LISTINGS (largest group with the same five inputs)",
        "-" * 60,
        f"{identical_summary['listings']} listings: "
        f"min ${identical_summary['min_price']:,.0f}, "
        f"10th pct ${identical_summary['p10_price']:,.0f}, "
        f"median ${identical_summary['median_price']:,.0f}, "
        f"90th pct ${identical_summary['p90_price']:,.0f}, "
        f"max ${identical_summary['max_price']:,.0f}",
    ]
    summary_text = "\n".join(lines)
    (OUTPUT_DIR / "summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"\nAll tables and figures saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
