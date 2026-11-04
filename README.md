# Predicting Housing Prices in King County — Regression Analysis

> House Price Prediction · Exploratory Data Analysis · Linear Regression · Ridge · Lasso  
> Python · Jupyter Notebook · Scikit-learn

---

## Project Description

This project analyzes residential property sales in King County, Washington, USA, using the King County House Sales dataset from Kaggle.

The main objective is to explore the factors associated with house prices and develop regression models capable of predicting residential property values based on their characteristics.

The analysis includes:

1. **Exploratory Data Analysis** — Examination of house prices, property characteristics, distributions, and correlations between numerical variables.
2. **Data Cleaning** — Identification and removal of invalid or potentially unreliable observations.
3. **Data Preprocessing** — Logarithmic transformation of the target variable and standardization of numerical predictors.
4. **Regression Modelling** — Development and comparison of Linear Regression, Ridge Regression, and Lasso Regression models.
5. **Model Evaluation** — Assessment of predictive performance using R², Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).

---

## Data Source

| Field | Detail |
|---|---|
| Dataset | King County House Sales |
| Location | King County, Washington, USA |
| Initial Records | 21,613 |
| Records after Cleaning | 21,596 |
| File | `kc_house_data.csv` |
| Format | CSV |

The dataset contains residential property sales information, including sale prices, number of bedrooms and bathrooms, living area, lot size, property condition, grade, construction year, and geographical coordinates.

The dataset is stored locally in the `data/` directory.

---

## Data Processing and Methodology

### Data Cleaning

A total of 17 observations were removed during the cleaning process:

- Properties with zero bedrooms or zero bathrooms.
- One property with 33 bedrooms and only 1.75 bathrooms, considered an unreliable observation.

The resulting dataset contains 21,596 records.

### Target Transformation

The original house price distribution showed a strong right skew. A logarithmic transformation (`np.log1p`) was applied to the target variable to reduce this skewness.

### Model Development

The dataset was divided into training (75%) and testing (25%) subsets, using a random state of 42.

A total of 17 numerical predictors were used, excluding the house ID, sale date, original price, logarithmic price, and ZIP code.

Three regression models were developed:

- **Linear Regression** — Baseline regression model.
- **Ridge Regression** — L2 regularization to reduce coefficient magnitude.
- **Lasso Regression** — L1 regularization, allowing some coefficients to become zero.

Ridge and Lasso hyperparameters were selected using GridSearchCV with five-fold cross-validation.

---

## Main Results

The three models achieved similar predictive performance on the test dataset.

| Model | Test R² | MAE ($) | RMSE ($) |
|---|---:|---:|---:|
| Linear Regression | 0.76 | 110,910.97 | 190,087.37 |
| Ridge Regression | 0.76 | 110,905.25 | 190,065.71 |
| Lasso Regression | 0.76 | 110,879.05 | 189,455.74 |

**Best hyperparameters:**

| Model | Best Alpha | Cross-validation R² |
|---|---:|---:|
| Ridge | 10 | 0.769 |
| Lasso | 0.001 | 0.769 |

Lasso achieved the lowest MAE and RMSE, although the differences between the three models were relatively small.

The Lasso model retained 16 of the 17 predictors, assigning a coefficient of zero to `sqft_above`.

### Effect of Target Transformation

An additional comparison was performed between Linear Regression models trained using the original house prices and the logarithmically transformed prices.

| Target Variable | MAE ($) | RMSE ($) |
|---|---:|---:|
| Original Price | 126,853.28 | 208,209.32 |
| Log-transformed Price | 110,910.97 | 190,087.37 |

The model trained with the logarithmic target achieved lower prediction errors after converting predictions back to the original dollar scale.

---

## Data Visualizations

The notebook includes the following visual analyses:

- Original house price distribution and logarithmic transformation.
- Bedroom and bathroom distributions before and after cleaning.
- Correlation matrix and heatmap.
- Variance Inflation Factor (VIF) analysis.
- Comparison of regression coefficients across Linear Regression, Ridge, and Lasso.

---

## Repository Structure

```text
Predicting-Housing-Prices-King-County/
│
├── data/
│   └── kc_house_data.csv
│
├── Predicting Housing Prices in King County.ipynb
│
└── README.md
```

---

## How to Run the Analysis

### Requirements

Python 3 and Jupyter Notebook are required.

Install the necessary libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```

### Run the Notebook

Clone the repository:

```bash
git clone https://github.com/cdmunozs/Predicting-Housing-Prices-King-County.git
```

Navigate to the project directory and launch Jupyter Notebook:

```bash
jupyter notebook
```

Open `Predicting Housing Prices in King County.ipynb` and run the cells sequentially.

Make sure the dataset is located inside the `data/` directory before running the notebook.

---

## Tech Stack

- **Python** — Main programming language.
- **Pandas & NumPy** — Data manipulation and numerical operations.
- **Matplotlib & Seaborn** — Data visualization.
- **Scikit-learn** — Data preprocessing, regression models, cross-validation, and model evaluation.
- **Statsmodels** — Variance Inflation Factor (VIF) analysis.
- **Jupyter Notebook** — Interactive analysis and documentation.

---

## Limitations and Future Improvements

The models assume linear relationships between the predictors and the logarithm of house prices. They also exclude ZIP code and sale date, meaning that some geographical and temporal differences in the housing market are not explicitly captured.

Future improvements could explore nonlinear regression methods, additional property characteristics, and model performance across different house price ranges.

---

## Author

Carlos Daniel Muñoz Sánchez

[GitHub](https://github.com/cdmunozs)
