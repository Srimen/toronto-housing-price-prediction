# Toronto Housing Price Prediction

**Live demo:** [https://toronto-housing-price-prediction-ehkzkhfd87jsd9v7tznxtk.streamlit.app/](https://toronto-housing-price-prediction-ehkzkhfd87jsd9v7tznxtk.streamlit.app/)

## Project Overview

This project compares Simple Linear Regression (SLR) and 
Multiple Linear Regression (MLR) to predict final residential 
property prices in Toronto, then tests a log-price version of 
the multiple regression model and deploys it as a Streamlit app.

## Project Objectives

- Investigate the relationship between housing characteristics 
  and final sale prices.
- Compare Simple and Multiple Linear Regression.
- Evaluate model accuracy and predictive performance.
- Identify model limitations and sources of prediction errors.
- Test whether log-transforming price improves accuracy.
- Provide an interactive app for price estimates.

## Dataset

The original Toronto housing dataset contains 10,775 listings.

The analysis focuses on four major property types 
(10,272 listings after cleaning):

- Condo Apartment
- Condo Townhouse
- Detached
- Semi-Detached

## Methodology

### Simple Linear Regression

Predictor:
- Bedrooms

Target:
- Final sale price

### Multiple Linear Regression

Predictors:
- Bedrooms
- Bathrooms
- Average square footage
- Parking spaces
- Property type

Property type is converted into numerical binary variables 
using one-hot encoding, with Condo Apt as the reference category.

### Log-Price Multiple Linear Regression

The same multiple regression model trained on log(price), with 
predictions converted back to dollars. This was tested because 
the original model underestimates expensive homes and housing 
prices are right-skewed.

### Training and Testing

- Training data: 70%
- Testing data: 30%
- Random state: 42
- Ordinary Least Squares (OLS)
- Mean-price baseline for comparison

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)
- Adjusted R-squared
- Median percentage error
- Share of predictions within 20% of the actual price

## Results

Test-set results (30% held out):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Mean-price baseline | $330,044 | $559,240 | -0.0016 |
| Simple Linear Regression | $275,763 | $475,131 | 0.277 |
| Multiple Linear Regression | $207,567 | $342,593 | 0.624 |
| Multiple Linear Regression (log price) | $199,281 | $355,431 | 0.60 |

Comparison of the two multiple regression models:

| Measure | Multiple LR | Multiple LR (log price) |
|---|---|---|
| Median percentage error | 19.8% | 18.3% |
| Predictions within 20% of actual | 50.6% | 53.4% |

The log-price model is more accurate for homes under $1M 
(MAE down about 15-19%) and slightly better on median and 
within-20% measures, but it has higher error for homes between 
$1M and $3M and slightly worse RMSE and R². For homes over $3M, 
the log-price model's MAE is about 8% lower ($1.71M to $1.58M).

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- OpenPyXL
- Streamlit

## Installation and Setup

Create a Python virtual environment:

```bash
python3 -m venv .venv
```

Activate the virtual environment on macOS:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Dataset Setup

Obtain the authorized copy of 
Toronto_Housing_Data_Clean_Final.xlsx and place it 
in the root directory alongside the Python script. 
The dataset is not included in this repository.

## Running the Project

Run the main analysis (SLR, MLR, baseline, figures and tables):

```bash
python toronto_housing_regression.py
```

All graphs, model results, regression coefficients, and 
statistical analysis tables are automatically saved 
in the results/ directory.

Compare the log-price model with the original multiple regression:

```bash
python log_price_model.py
```

## Streamlit App

The app estimates a home price from bedrooms, bathrooms, size, 
parking, and property type, and shows a typical error range, 
the median price of similar listings, and where the estimate 
falls among listings of the same type.

The app reads `app_data.json` (model coefficients and summary 
statistics only, no individual listings), so it runs without 
the dataset. To regenerate that file after changing the model 
(requires the dataset):

```bash
python build_app_data.py
```

Run the app locally:

```bash
streamlit run app.py
```

## Project Files

- `toronto_housing_regression.py`: main analysis and figures
- `log_price_model.py`: log-price model comparison
- `build_app_data.py`: exports model coefficients for the app
- `app.py`: Streamlit app
- `app_data.json`: model data used by the app
- `results/`: tables and figures

## Visualizations

### Housing Price Distribution

![Price Distribution](results/fig1_price_distribution.png)

### Simple Linear Regression

![Simple Linear Regression](results/fig2_slr_fit.png)

### Multiple Linear Regression

![Multiple Linear Regression](results/fig3_mlr_actual_vs_predicted.png)

### Model Performance Comparison

![Model Comparison](results/fig4_model_comparison.png)

### Error Analysis by Price Range

![Error Analysis](results/fig5_error_by_price_range.png)

### Identical Property Characteristics

![Identical Listings](results/fig6_identical_listings.png)

## Limitations

Housing prices are influenced by additional factors such as 
neighbourhood, property condition, renovations, and market 
conditions that are not fully represented in the model.

The models underestimate homes over $3M, which are rare in 
the data, and the log-price model has higher error for homes 
between $1M and $3M.

The model is intended for data analysis and general price 
estimation rather than professional property appraisals.

