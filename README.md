# Restaurant Customer Visit Prediction

A Machine Learning and Statistical Learning project focused on predicting whether a restaurant customer is a frequent visitor using customer demographics, preferences and satisfaction ratings.

The project explores the application of exploratory data analysis, statistical inference, dimensionality reduction, clustering and supervised classification to a small, imbalanced customer dataset.

## Project Objective

Regular customers contribute to restaurant revenue and long-term customer retention. Identifying potential frequent visitors from their profiles and restaurant ratings could help businesses make more informed customer engagement and loyalty decisions.

The objective is to develop and evaluate classification models that predict whether a customer frequently visits a restaurant.

**Problem type:** Binary classification  
**Target variable:** `Often A S` (Yes / No)  
**Original dataset:** 202 observations and 15 columns  
**Cleaned dataset:** 199 observations  
**Frequent visitors:** Approximately 14% of the original dataset

## Repository Contents

| File | Description |
|---|---|
| `Cuisine_rating.csv` | Dataset containing restaurant customer information, preferences and ratings |
| `Frequent cuisine customers Classification.ipynb` | Jupyter Notebook containing the complete analysis, preprocessing, modelling, evaluation and interpretation |
| `README.md` | Project documentation |

## Project Workflow

The project follows a structured statistical learning and machine learning workflow:

1. Data loading and structural inspection
2. Data quality assessment and cleaning
3. Exploratory Data Analysis (EDA)
4. Correlation analysis and statistical investigation
5. Feature selection and preprocessing
6. Principal Component Analysis (PCA)
7. K-means clustering
8. Supervised classification
9. Hyperparameter tuning and cross-validation
10. Classification threshold optimisation
11. Test-set evaluation and model interpretation

## Data Quality and Preprocessing

Three important data quality challenges were identified.

### 1. Target leakage

The combination of `Alcohol` and `Smoker` perfectly determined the target variable. All 28 frequent visitors were associated with frequently drinking alcohol and frequently smoking.

These variables were excluded from the predictive features to prevent target leakage.

### 2. Repeated customer observations

The second half of the dataset largely repeated customer profiles from the first half. In 99 out of 100 pairs, the customer profiles were identical, although some ratings and area codes differed.

To prevent information leakage, related observations were kept together during data splitting and cross-validation.

### 3. Data cleaning

The following actions were performed:

- Removed two exact duplicate rows.
- Removed one observation without food, service and overall ratings.
- Standardised inconsistent location labels.
- Removed unreliable area codes.
- Excluded `User ID` as a predictive feature.
- Excluded `Overall Rating` because it was redundant with food and service ratings.

The resulting dataset contained 199 observations.

### Feature preprocessing

- `StandardScaler` was used for numerical features.
- `OneHotEncoder` was used for categorical features.
- `ColumnTransformer` applied the appropriate transformations to different feature groups.
- `Pipeline` organised preprocessing and model fitting.

Preprocessing was fitted within the cross-validation process to prevent data leakage.

## Exploratory Data Analysis

EDA was used to investigate customer characteristics, target distribution and relationships between variables.

Key findings:

- Frequent visitors gave higher average food ratings (4.18 versus 3.08).
- Frequent visitors gave higher average service ratings (4.00 versus 3.12).
- Frequent visitors were younger on average.
- Budget showed little difference between the two target groups.
- Marital status showed differences in frequent-visitor proportions.

Both Pearson and Spearman correlation analyses were performed to investigate linear and monotonic relationships.

## Unsupervised Learning

### Principal Component Analysis (PCA)

PCA was applied to explore the structure of the customer data and reduce dimensionality.

Key findings:

- PC1 explained approximately 18% of the variance.
- PC2 explained approximately 15.8%.
- The first four principal components explained approximately 61% of the total variance.
- Eight components were required to explain 80% of the variance.

The first principal component broadly reflected younger customers, single marital status and higher satisfaction ratings.

### K-means Clustering

K-means was used to investigate whether customers naturally formed distinct behavioural segments.

The Elbow Method and Silhouette Score were used to assess the clustering structure.

The silhouette scores remained relatively low, approximately 0.12–0.14.

**Finding:** The analysis did not identify clearly separated natural customer segments using the selected features and K-means approach.

## Supervised Machine Learning

Five classification models were implemented and compared:

| Model | Purpose |
|---|---|
| Logistic Regression | Interpretable classification baseline |
| PCA + Logistic Regression | Classification after dimensionality reduction |
| Linear Discriminant Analysis (LDA) | Supervised classification using class separation |
| Decision Tree | Rule-based classification |
| Random Forest | Ensemble classification using multiple decision trees |

### Handling Class Imbalance

The target variable was imbalanced, with frequent visitors representing a small proportion of the dataset.

Class weighting (`class_weight="balanced"`) was applied to Logistic Regression, Decision Tree and Random Forest to give greater importance to the minority class.

LDA was fitted using equal class priors of 0.5 for each class.

### Model Validation and Hyperparameter Tuning

Five-fold `StratifiedGroupKFold` cross-validation was used for model evaluation and hyperparameter tuning.

This approach helped preserve class proportions while ensuring that related customer observations remained in the same fold.

ROC AUC was used as the primary model-selection metric because accuracy alone can be misleading for imbalanced classification problems.

The following hyperparameters were investigated:

- Logistic Regression: regularisation parameter `C`.
- PCA + Logistic Regression: number of components and `C`.
- Random Forest: `max_depth`, `min_samples_leaf` and `max_features`.
- Decision Tree: cost-complexity pruning parameter `ccp_alpha`.

The Decision Tree was further evaluated using the one-standard-error (1-SE) rule to select a simpler model whose cross-validation performance was within one standard error of the best-performing tree.

## Classification Threshold Optimisation

A default probability threshold of 0.50 was not automatically assumed.

Instead, a separate threshold was selected for each model using out-of-fold predicted probabilities from the training data.

Youden's J statistic was used to identify the threshold that maximised the combined sensitivity and specificity.

The test dataset was reserved for final evaluation.

## Model Evaluation

The final models were evaluated on the held-out test dataset using:

- Accuracy
- Balanced Accuracy
- Precision
- Recall (Sensitivity)
- F1-score
- ROC AUC
- Confusion Matrix

### Test-set Results

| Model | Accuracy | Balanced Accuracy | Recall | Precision | F1-score | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.600 | 0.557 | 0.500 | 0.150 | 0.231 | 0.750 |
| PCA + Logistic Regression | 0.680 | 0.674 | 0.667 | 0.222 | 0.333 | 0.754 |
| LDA | 0.520 | 0.439 | 0.333 | 0.091 | 0.143 | 0.439 |
| Decision Tree | 0.880 | 0.500 | 0.000 | 0.000 | 0.000 | 0.564 |
| Random Forest | 0.380 | 0.648 | 1.000 | 0.162 | 0.279 | 0.697 |

### Key Findings

**PCA + Logistic Regression achieved the strongest overall test performance**, with:

- ROC AUC: 0.754
- Balanced Accuracy: 0.674
- Recall: 0.667
- F1-score: 0.333

Random Forest identified all six frequent visitors in the test set but generated 31 false positives, resulting in low precision.

The Decision Tree achieved 88% accuracy but failed to identify any frequent visitors. This demonstrates why accuracy alone is insufficient for evaluating an imbalanced classification problem.

## Statistical Inference and Model Interpretation

An additional statistical investigation was performed using an unpenalised Logistic Regression model implemented with `statsmodels`.

The inference analysis used one observation per customer to avoid treating repeated customer profiles as independent observations.

The following methods were applied:

- Wald test for individual predictor significance.
- Likelihood Ratio Test (LRT) for overall model significance.
- Odds ratios and 95% confidence intervals.
- Variance Inflation Factor (VIF) for multicollinearity assessment.

### Statistical Findings

- The Likelihood Ratio Test indicated that the four numerical predictors jointly improved model fit compared with the intercept-only model (p = 0.002).
- Food Rating was the only individually statistically significant predictor at the 5% significance level (p = 0.010).
- Food Rating had an odds ratio of approximately 2.017.
- VIF values ranged from 1.01 to 1.02, indicating no meaningful multicollinearity among the numerical predictors.

Random Forest feature importance and Logistic Regression coefficients were also examined to understand the contribution of individual features.

Food Rating and Service Rating emerged as important predictors.

## Limitations

The results should be interpreted with caution.

- The original dataset contained only 202 observations.
- Repeated customer profiles reduced the effective number of independent customer profiles to approximately 100.
- Only 13 distinct frequent visitors were available in the one-copy statistical inference dataset.
- The small number of positive observations limits the reliability of model evaluation.
- Precision remained low across the classification models.
- The models have not been validated on a larger, independent external dataset.

Consequently, the models are useful for exploring customer behaviour and demonstrating statistical learning techniques, but they are not yet reliable enough for automated individual customer targeting.

## Technologies and Libraries

The project was implemented in Python using:

- Python
- Jupyter Notebook
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Statsmodels

## Getting Started

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd restaurant-customer-visit-prediction
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib scikit-learn statsmodels jupyter
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

`Frequent cuisine customers Classification.ipynb`

### 4. Run the notebook

Ensure `Cuisine_rating.csv` is in the same directory as the notebook, then execute the notebook cells sequentially.

The notebook loads the dataset using:

```python
df = pd.read_csv("Cuisine_rating.csv")
```

## Conclusion

This project demonstrates an end-to-end statistical learning workflow, from data quality investigation and exploratory analysis to unsupervised learning, supervised classification, model validation and statistical inference.

The analysis highlights the importance of identifying target leakage, handling repeated observations, accounting for class imbalance and selecting appropriate evaluation metrics.

Although PCA + Logistic Regression achieved the strongest overall test performance, the limited sample size and low precision highlight the need for additional customer data and independent validation before practical application.

**Key takeaway:** Understanding why customers return is just as important as predicting who will return.
