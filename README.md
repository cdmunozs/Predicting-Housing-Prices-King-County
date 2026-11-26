# Predicting Housing Prices in King County

> Regression analysis · Linear Regression · Ridge Regression · Lasso Regression · Python · Scikit-learn

Predicting the sale price of houses in King County, Washington (USA), and finding out what limits the accuracy of simple linear models.

---

## Key Findings

- **Linear Regression, Ridge and Lasso perform almost identically** on the original predictors (test R² ≈ 0.76 on the log scale, MAE ≈ $111K). Regularization barely helps because the models are not overfitting (train R² 0.77 vs. test R² 0.76).
- **Log-transforming the target helps in real dollars:** MAE drops from $126.9K to $110.9K (about -12.6%) and RMSE from $208.2K to $190.1K (about -8.7%).
- **Errors are largest for expensive homes.** Residuals fan out above roughly $2M, which pointed to missing location detail.
- **Adding ZIP code is the biggest improvement:** test R² rises from 0.76 to 0.87-0.88 and MAE falls from about $111K to about $76K. Better features mattered much more than a better algorithm.

---

## Project Description

**Goal:** predict `price` for King County homes and understand which features drive it.

**Questions the project answers**

1. How well can a simple linear model predict price from structural features?
2. Does regularization (Ridge / Lasso) improve on that baseline?
3. Does transforming the target (log price) help, given how skewed prices are?
4. Where do the models fail, and can that be fixed?

**Workflow**

1. **Exploratory Data Analysis:** price distribution, bedroom/bathroom distributions, correlations and multicollinearity (VIF).
2. **Data Cleaning:** removal of 17 invalid or unreliable observations.
3. **Preprocessing:** log transformation of the target and standardization of the predictors.
4. **Modelling:** Linear Regression, Ridge and Lasso, tuned with `GridSearchCV`.
5. **Evaluation:** R², MAE and RMSE, plus actual-vs-predicted and residual analysis.
6. **Follow-up experiment:** adding ZIP code (as dummy variables) to test whether location explains the largest errors.

---

## Data Source

| Field | Detail |
|---|---|
| Dataset | King County House Sales (Kaggle) |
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

17 observations (under 0.1% of the data) were removed:

- 16 properties with zero bedrooms or zero bathrooms.
- 1 property with 33 bedrooms and only 1.75 bathrooms.

These were treated as data-entry errors. This is a judgment call, and a few rows may have been legitimate.

### Target Transformation

Price is strongly right-skewed (skewness 4.02). Applying `np.log1p` reduces it to 0.43, so the models are trained on `log(price)`. Predictions are converted back to dollars with `np.expm1` when reporting MAE and RMSE.

### Model Development

- **Train/test split:** 75% / 25%, `random_state=42`.
- **Predictors (17):** all numeric features except `id`, `date`, `price`, `price_log` and `zipcode`. Latitude and longitude are included as numeric features.
- **Scaling:** `StandardScaler` inside a `Pipeline`, so it is fit only on training data.
- **Models:** Linear Regression (baseline), Ridge (L2) and Lasso (L1).
- **Tuning:** Ridge and Lasso alphas were selected with `GridSearchCV` and cross-validation.

---

## Results

> R² is computed on the **log-price** scale, where the models are trained. MAE and RMSE are in **dollars**.

### Baseline models (17 numeric predictors)

| Model | Test R² | MAE ($) | RMSE ($) |
|---|---:|---:|---:|
| Linear Regression | 0.76 | 110,910.97 | 190,087.37 |
| Ridge Regression | 0.76 | 110,905.25 | 190,065.71 |
| Lasso Regression | 0.76 | 110,879.05 | 189,455.74 |

| Model | Best alpha | Cross-validation R² |
|---|---:|---:|
| Ridge | 10 | 0.769 |
| Lasso | 0.001 | 0.769 |

Lasso has the lowest errors, but the margin is tiny (about $32 in MAE, around 0.3% in RMSE versus Linear Regression). Lasso sets the coefficient of `sqft_above` to zero and shifts its weight to `sqft_living`, which is consistent with the collinearity found in the VIF analysis.

### Effect of the target transformation

| Target | MAE ($) | RMSE ($) |
|---|---:|---:|
| Original price | 126,853.28 | 208,209.32 |
| Log-transformed price | 110,910.97 | 190,087.37 |

### Adding ZIP code

After the residual analysis showed larger errors for expensive homes, ZIP code was added as dummy variables (70 ZIP codes, 86 features in total) and the same three models were retrained on the same split.

| Model | Test R² | MAE ($) | RMSE ($) |
|---|---:|---:|---:|
| Linear Regression + ZIP | 0.88 | 76,400.66 | 170,584.43 |
| Ridge Regression + ZIP | 0.88 | 76,428.41 | 170,777.00 |
| Lasso Regression + ZIP | 0.87 | 76,832.21 | 167,923.85 |

MAE improves by roughly 31% compared with the baseline. RMSE improves much less (about $190K to about $168K), so very expensive homes remain hard to predict.

---

## Data Visualizations

- Price distribution before and after the log transformation.
- Bedroom and bathroom distributions before and after cleaning.
- Correlation matrix and heatmap, and VIF table.
- Coefficient comparison across Linear Regression, Ridge and Lasso.
- Actual vs. predicted prices and residual plots.
- Median price by ZIP code, and actual vs. predicted with and without ZIP code.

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

## How to Run 

Python 3.12 or later is recommended (the notebook uses f-string syntax that older versions do not support) and Jupyter Notebook.

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```

Or, if the repository includes a `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Run the notebook

```bash
git clone https://github.com/cdmunozs/Predicting-Housing-Prices-King-County.git
cd Predicting-Housing-Prices-King-County
jupyter notebook
```

Open `Predicting_Housing_Prices_in_King_County.ipynb` and run the cells in order. Make sure `kc_house_data.csv` is inside the `data/` folder first.

---

## Tech Stack

- **Python:** main language.
- **Pandas and NumPy:** data manipulation.
- **Matplotlib and Seaborn:** visualization.
- **Scikit-learn:** preprocessing, models, cross-validation and evaluation.
- **Statsmodels:** Variance Inflation Factor (VIF).
- **Jupyter Notebook:** analysis and documentation.

---

## Limitations and Future Work

**Limitations**

- The models assume linear relationships between the predictors and log price.
- Even after adding ZIP code, errors remain larger for high-priced homes, and residuals show signs of heteroscedasticity.
- Results come from a single train/test split.
- The best Lasso alpha (0.001) is at the lower edge of the search grid, and the ZIP models reuse the baseline alphas instead of being tuned again.
- Sale date was not used, so time trends in the market are not captured.
- The cleaning step removed 17 rows by judgment, which is reasonable but subjective.

**Future work**

- Try non-linear models (for example, tree-based ensembles) and non-linear location features.
- Engineer features from the sale date (year, month) and from renovation status.
- Evaluate performance by price range and use repeated cross-validation.
- Re-tune Ridge and Lasso with the ZIP code features.

---

## Author

Carlos Daniel Muñoz Sánchez

[GitHub](https://github.com/cdmunozs)
