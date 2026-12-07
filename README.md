# Toronto Housing Price Prediction

## Project Overview

This project compares Simple Linear Regression (SLR) and 
Multiple Linear Regression (MLR) to predict final residential 
property prices in Toronto.

Developed for IMCS 3010U - Integrated Application Project I 
at Ontario Tech University.

## Project Objectives

- Investigate the relationship between housing characteristics 
  and final sale prices.
- Compare Simple and Multiple Linear Regression.
- Evaluate model accuracy and predictive performance.
- Identify model limitations and sources of prediction errors.

## Dataset

The original Toronto housing dataset contains 10,775 listings.

The analysis focuses on four major property types:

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

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- OpenPyXL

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

## Running the Project

```bash
python toronto_housing_regression.py
```

All graphs, model results, regression coefficients, and 
statistical analysis tables are automatically saved 
in the results/ directory.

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

The model is intended for academic analysis and general price 
estimation rather than professional property appraisals.

## Academic Information

University: Ontario Tech University

Course: IMCS 3010U - Integrated Application Project I

Semester: Fall 2026
