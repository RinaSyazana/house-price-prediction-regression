# House Price Prediction (Regression)

A supervised machine learning project that applies regression techniques to predict house prices using a public housing dataset.

## Table of contents

- [Project overview](#project-overview)
- [Problem statement](#problem-statement)
- [Dataset](#dataset)
- [Features](#features)
- [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
- [Modeling approach](#modeling-approach)
- [Evaluation metrics](#evaluation-metrics)
- [How to run](#how-to-run)
- [Files in this repository](#files-in-this-repository)
- [Dependencies](#dependencies)
- [Author](#author)
- [License](#license)

---

## Project overview

This repository contains a Jupyter Notebook (`house_price_prediction.ipynb`) that walks through a full machine learning workflow to predict house prices from property attributes. The notebook demonstrates data loading, exploratory data analysis, preprocessing, training a baseline regression model, and evaluating its performance.

## Problem statement

Predict the sale price of houses (a continuous target) from features such as area, number of bedrooms and bathrooms, parking space, and several categorical attributes. This is a supervised regression problem.

## Dataset

The notebook loads a dataset from Kaggle (the notebook uses the `kagglehub` helper to download the file):

- Kaggle dataset: `yasserh/housing-prices-dataset`
- File used: `Housing.csv`

Dataset snapshot (as used in the notebook): 545 rows × 13 columns.

Notes:
- If you cannot use `kagglehub`, you can alternatively download `Housing.csv` from the Kaggle dataset page and place it in the repository or load it directly into the notebook.

## Features

The dataset includes the following columns (the notebook lists these as the predictive features and target):

- Target
  - `price` (numeric) — target variable to predict

- Numerical features
  - `area`
  - `bedrooms`
  - `bathrooms`
  - `stories`
  - `parking`

- Categorical / boolean features
  - `mainroad` (yes/no)
  - `guestroom` (yes/no)
  - `basement` (yes/no)
  - `hotwaterheating` (yes/no)
  - `airconditioning` (yes/no)
  - `prefarea` (yes/no)
  - `furnishingstatus` (furnished / semi-furnished / unfurnished)

## Exploratory Data Analysis (EDA)

The notebook demonstrates basic EDA steps including:

- Inspecting dataframe shape and columns (`df.shape`, `df.columns`) — the dataset contains 545 rows and 13 columns.
- Data types and non-null counts (`df.info()`), showing a mix of numeric and object columns.
- Checking for missing values (`df.isnull().sum()`), which the notebook shows are zero for all columns.
- Summary statistics for numeric columns (`df.describe()`).
- Visualizations such as distribution plots, pairwise plots and a correlation heatmap (the notebook contains plotting cells using `matplotlib` and `seaborn`).

These steps help identify relationships between features and the target, and reveal which features may need encoding or scaling.

## Modeling approach

The notebook implements a baseline pipeline roughly following these steps:

1. Preprocessing
   - Encode binary categorical columns (e.g., `yes`/`no`) to 1/0.
   - One-hot encode multi-class categorical columns (e.g., `furnishingstatus`).
   - (Optional) Feature scaling if needed for models that require it.

2. Train/test split
   - Split the data into training and test sets (the notebook uses scikit-learn's `train_test_split`).

3. Baseline model
   - Fit a simple Linear Regression model (`sklearn.linear_model.LinearRegression`) as a baseline.

4. Evaluation
   - Evaluate predictions on the test set using regression metrics (see below).

The notebook imports and uses the following scikit-learn utilities:
- `LinearRegression` (model)
- `train_test_split` (data splitting)
- `mean_absolute_error`, `mean_squared_error`, `r2_score` (evaluation)

## Evaluation metrics

The notebook calculates standard regression metrics to assess model performance on the held-out test set:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE) and Root Mean Squared Error (RMSE)
- R-squared (R²)

The notebook includes the evaluation code and prints the resulting scores so you can inspect how well the baseline model performs.

## How to run

Option A — Open in Google Colab
1. Open `house_price_prediction.ipynb` in Colab (you can upload the notebook to Colab or open it directly from GitHub using the `Open in Colab` extension). The notebook uses `kagglehub` to download the dataset automatically when run in Colab.

Option B — Run locally
1. Clone the repository:

   git clone https://github.com/RinaSyazana/house-price-prediction-regression.git
   cd house-price-prediction-regression

2. (Recommended) Create and activate a virtual environment:

   python -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   .\.venv\Scripts\activate  # Windows

3. Install dependencies:

   pip install -r requirements.txt

   If `requirements.txt` is not present, install the main packages used in the notebook:

   pip install numpy pandas matplotlib seaborn scikit-learn kagglehub jupyter

4. Start Jupyter Notebook and open `house_price_prediction.ipynb`:

   jupyter notebook

5. Run the notebook cells in order. If you don't want to use `kagglehub`, download `Housing.csv` from the Kaggle dataset and place it in the repository root, then replace the dataset loading cell to use `pd.read_csv('Housing.csv')`.

## Files in this repository

- `house_price_prediction.ipynb` — the main notebook with the complete analysis and modeling steps.
- `README.md` — this file.

(If you add scripts or saved models later, list them here.)

## Dependencies

The notebook uses the following Python packages (examples):

- Python 3.8+
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- kagglehub (used in the notebook to download the dataset from Kaggle)
- jupyter

Pin versions in a `requirements.txt` if you want reproducible runs.

## Author

RinaSyazana

## License

This project is provided under the MIT License. Feel free to reuse and adapt the code — please include attribution where appropriate.
