
# Housing Data Analysis

Predicting residential sale prices with scikit-learn. The project cleans an 80-feature housing dataset, explores what relates to price, and compares a K-Nearest Neighbors model and a Random Forest, each with default settings and tuned with grid search.

**Author:** Sheel Vohra

## Business question

What features of a home relate to its sale price, and how accurately can sale price be predicted from those features?

## Data

- 1,460 homes and 81 columns (80 features plus the target), with the training set from the Ames, Iowa housing data used in the Kaggle "House Prices" competition
- **Target:** `SalePrice`
- **Problem type:** regression
- **Feature types:** lot and land (size, shape, slope), building (type, style, year built, remodel year), quality and condition ratings (overall, exterior, kitchen, basement, garage), living area, basement, garage, fireplaces, porch and deck, pool, neighborhood, and sale details

## Data cleaning

| Issue | Handling |
|---|---|
| No duplicate rows | None needed |
| Many columns with missing values, mostly because the home lacks the feature (no pool, alley, fence, fireplace, basement, or garage) | Treated a missing value as "feature not present": categorical columns filled with `None` or `No`, and numeric garage and masonry columns filled with 0 |
| `LotFrontage` missing for 259 homes | Filled with 0. This is a simplification, because a home with missing frontage does not truly have 0 feet of frontage |
| `Electrical` missing for 1 home | Filled with the most common value (`SBrkr`) |
| `MSSubClass` and `MoSold` stored as numbers although they are categories | Converted to category labels |
| Ordered quality and condition ratings (for example Poor to Excellent) stored as text | Encoded as ordered numbers (for example 0 to 5) so models can use the order |
| `Id` column | Dropped before modeling |

## Exploratory analysis

Features most correlated with `SalePrice`:

| Feature | Correlation |
|---|---|
| `OverallQual` (overall material and finish quality) | 0.79 |
| `GrLivArea` (above-ground living area) | 0.71 |
| `ExterQual` (exterior quality) | 0.68 |
| `KitchenQual` (kitchen quality) | 0.66 |
| `GarageCars` (garage capacity) | 0.64 |
| `GarageArea` | 0.62 |
| `TotalBsmtSF` (basement area) | 0.61 |
| `1stFlrSF` | 0.61 |
| `BsmtQual` (basement quality) | 0.59 |
| `FullBath` | 0.56 |

- Larger and higher-quality homes sell for more.
- Sale prices are right-skewed, with most homes below about $300,000 and a tail of expensive outliers.
- Correlations measure association and do not show that a feature causes a higher price.

## Modeling

Both models run in a scikit-learn pipeline: mean imputation and standard scaling for numeric columns, most-frequent imputation and one-hot encoding for categorical columns. Data was split 75/25 with `random_state=42` (1,095 training homes and 365 test homes).

**K-Nearest Neighbors** predicts a home's price from the average price of its most similar homes. Because it relies on distances between homes, it depends on the scaling step. Tuned with `GridSearchCV` over `n_neighbors` (5, 7, 9, 11) and `leaf_size` (15, 20, 30). Best settings found: 9 neighbors, leaf size 15.

**Random Forest** averages the predictions of many decision trees, each trained on a random sample of homes and features. This handles non-linear relationships and interactions between features, and reduces the overfitting seen in a single tree. Tuned with `GridSearchCV` over `max_depth` (None, 5), `n_estimators` (200, 300, 500), and `min_samples_split` (2, 4).

## Results

| Model | Train RMSE | Test RMSE | Train R² | Test R² |
|---|---|---|---|---|
| KNN (default) | $31,699 | $36,893 | 0.835 | 0.806 |
| KNN (tuned) | $34,015 | $36,519 | 0.809 | 0.810 |
| Random Forest (default) | $11,905 | $27,490 | 0.977 | 0.892 |
| **Random Forest (tuned)** | **$11,315** | **$26,739** | **0.979** | **0.898** |

## Findings

- **The tuned Random Forest performed best on unseen data**, explaining about 90% of the variance in sale price with a typical error (RMSE) of about $26,700. It beat the tuned KNN by about $9,800 in RMSE.
- **Tuning helped modestly.** It moved the Random Forest test R² from 0.892 to 0.898 and the KNN test R² from 0.806 to 0.810.
- **The Random Forest still fits the training data much better than the test data** (R² 0.979 against 0.898), which suggests some overfitting. Test performance is still strong.
- Quality and size features dominate the correlation analysis, led by overall quality and living area.

## Limitations

- The tuning grid was small, and the best Random Forest settings are not printed in the notebook.
- No feature importances were calculated, so the list of price drivers comes from correlation analysis only.
- `LotFrontage` was filled with 0, and "missing means the feature is absent" was assumed for several columns.
- The target was not log-transformed, even though prices are right-skewed.
- A single train/test split was used, so the results could vary with a different split.

## Next steps

- Print the best parameters and report Random Forest feature importances
- Log-transform `SalePrice` and compare
- Try gradient boosting and a regularized linear model (Ridge or Lasso) as baselines
- Use cross-validation instead of a single split
- Treat missing `LotFrontage` more carefully, for example by neighborhood median

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Google Colab

## How to run

1. Open `Project_2_Final.ipynb` in Google Colab or Jupyter.
2. Update the file path in the data-loading cell to point to your copy of the housing training CSV. The notebook currently reads from Google Drive.
3. Run all cells.
