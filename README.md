# Explainable Machine Learning: Stroke Prediction

A collection of three end-to-end Machine Learning projects covering **binary classification with imbalanced data** and a strong emphasis on **Explainable AI (XAI)**. Each notebook follows a complete ML workflow — dataset loading and preparation, model training, and rigorous model explanation — documented in detail to demystify "black-box" models in a healthcare context.

## Contents

| Notebook | Task | Dataset | Core Challenge |
|---|---|---|---|
| [`naiveBayes.ipynb`](naiveBayes.ipynb) | Binary classification | `healthcare-dataset-stroke-data.csv` (5,110 instances) | Class imbalance, probabilistic generative explanations (prior probabilities, class-conditional distributions) |
| [`XGBoost.ipynb`](XGBoost.ipynb) | Binary classification | `healthcare-dataset-stroke-data.csv` (5,110 instances) | Class imbalance, tree-based boosting explanations (Entropy, Information Gain) |
| [`logisticRegression.ipynb`](logisticRegression.ipynb) | Binary classification | `healthcare-dataset-stroke-data.csv` (5,110 instances) | Class imbalance, linear model inference (Odds ratios, p-values, t-values) |

All notebooks are self-contained and structured with clear methodology sections explaining not just *what* prediction was made, but *why* — utilizing both model-specific intrinsic properties and model-agnostic post-hoc techniques.

---

## Project Summaries

### 1–3. Stroke Prediction in Healthcare (Binary Classification)
A three-part study predicting whether a patient experiences a stroke based on 11 clinical, behavioral, and demographic features (such as age, hypertension, average glucose level, and BMI). Covers:
* **Data preparation:** One-hot encoding of categorical variables, addressing 201 missing BMI values using `KNNImputer` (k=5) to preserve local correlations, and utilizing a stratified 80/20 train/test split to preserve the natural 5% stroke prevalence.
* **Class imbalance handling:** `SMOTE` oversampling applied strictly to the training set for the Logistic Regression and Naive Bayes models, and `scale_pos_weight` adjustments utilized natively within the XGBoost model.
* **Model benchmarking and evaluation:** Models are evaluated prioritizing Recall (Sensitivity) and ROC-AUC over pure accuracy, which is a critical necessity in medical screening to prevent dangerous False Negatives.
* **Model-Specific Interpretation:** 
  * *Logistic Regression:* Evaluated unregularized linear coefficients, Odds Ratios with 95% confidence intervals, and statistical significance (p-values) using `statsmodels`.
  * *XGBoost:* Interpreted tree-based splits through Entropy and Information Gain.
  * *Gaussian Naive Bayes:* Analyzed learned prior probabilities and class-conditional means ($\Delta\mu$) and variances.
* **Local Model-Agnostic Explanations:** Integrated LIME and SHAP across all notebooks to provide localized explanations.
* **Targeted Instance Analysis:** Extracted specific test cases—a True Positive (high confidence), a False Negative (worst model failure, e.g., a 14-year-old patient), and a False Positive/True Negative—to consistently compare how different algorithms and XAI methods interpret the exact same patients.

---

## Technologies & Libraries

**Language:** Python 3

**Data handling & analysis**
* `pandas`, `numpy`

**Visualization**
* `matplotlib`, `seaborn`

**Classical ML / preprocessing**
* `scikit-learn` — classifiers (`LogisticRegression`, `GaussianNB`), metrics (`roc_auc_score`, `confusion_matrix`), imputers (`KNNImputer`), data splitting

**Gradient boosting**
* `XGBoost`

**Imbalanced learning**
* `imbalanced-learn` (`SMOTE`)

**Statistical Modeling & Explainability**
* `statsmodels` — Logistic regression inference (Logit), p-values, t-values, and confidence intervals
* `SHAP` (SHapley Additive exPlanations)
* `LIME` (Local Interpretable Model-agnostic Explanations)

---

## Skills Demonstrated

* End-to-end ML pipeline design (ingestion → preprocessing → modeling → XAI explanation → evaluation).
* Handling real-world clinical data: missing values, mixed data types, and highly imbalanced target variables.
* Proper data leakage prevention (e.g., fitting `KNNImputer` and `SMOTE` only on training data).
* Context-aware categorical encoding (e.g., using `drop_first=True` for linear model inference to prevent perfect multicollinearity).
* Deep understanding of algorithmic mathematics: log-odds formulas, Bayes' theorem, Gaussian density functions, and tree-based Entropy.
* Extracting actionable clinical insights (e.g., translating Odds Ratios into real-world stroke risk multipliers).
* Comparative model evaluation across probabilistic, linear, and tree-based boosting approaches.

---

## Repository Structure

```text
Explainable-ML-Stroke-Prediction/
├── naiveBayes.ipynb                 # Stroke prediction & XAI via Gaussian Naive Bayes
├── XGBoost.ipynb                    # Stroke prediction & XAI via XGBoost
├── logisticRegression.ipynb         # Stroke prediction & XAI via Logistic Regression
└── README.md