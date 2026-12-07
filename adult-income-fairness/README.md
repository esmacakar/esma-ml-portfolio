# Adult Income: Prediction and Fairness Analysis

Predicting whether a person earns more than $50K per year from census data, and measuring whether the model treats women and men equally.

![Fairness metrics by sex](images/fairness_by_sex.png)

## Question

A classifier can be accurate overall and still be unfair to a group. This project trains income prediction models on the UCI Adult dataset and then asks:

1. Does the model identify high earners equally well for women and men?
2. Does removing the `sex` column from the features make the model fair?

## Data

[UCI Adult / Census Income](https://archive.ics.uci.edu/dataset/2/adult) (1994 US census, 48,842 records, 14 features). Licensed under CC BY 4.0. The combined train and test files are included in `data/adult.csv`.

## Method

- **Cleaning:** missing values (`?`), inconsistent labels (`>50K.` vs `>50K`), duplicates, rare countries grouped into `Other`; `education` (duplicate of `education-num`) and `fnlwgt` (census sampling weight) dropped.
- **Leakage-safe preprocessing:** stratified train/test split first; missing values imputed with group-wise modes learned on the training set only; scaler fitted on the training set only.
- **Models:** majority-class baseline, logistic regression, random forest.
- **Evaluation:** accuracy, macro F1 and ROC-AUC (accuracy alone is misleading because only 24% of people earn >$50K).
- **Fairness:** selection rate (demographic parity) and true positive rate (equal opportunity) per sex.

## Results

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---|---|---|
| Baseline (majority class) | 0.761 | 0.432 | 0.500 |
| Logistic regression | 0.846 | 0.775 | 0.901 |
| Random forest | 0.869 | 0.806 | 0.922 |

Fairness of the random forest on the test set:

| Group | Actual >50K rate | Predicted >50K rate | True positive rate |
|---|---|---|---|
| Female | 11.5% | 6.7% | 48.8% |
| Male | 30.4% | 25.5% | 65.3% |

**Key findings**

- The model **amplifies** the gender gap in the data: it identifies about 65% of high-earning men but only about 49% of high-earning women.
- Removing the `sex` column barely changes this (equal opportunity difference 0.165 → 0.154), because other features act as **proxies**. In particular, `relationship` (`Husband` / `Wife`) reveals sex almost perfectly.
- Fairness cannot be achieved by simply hiding a sensitive attribute.

## Limitations and next steps

- 1994 US data; not representative of today's labor market.
- Only sex was analyzed; race and intersectional groups are future work.
- No hyperparameter tuning or cross-validation yet.
- Next: apply a fairness intervention (per-group thresholds or a constrained learner such as `fairlearn`) and measure the fairness–performance trade-off.

## How to run

```bash
pip install -r ../requirements.txt
jupyter notebook adult_income_fairness.ipynb
```

Run the notebook from this folder so that `data/adult.csv` is found.
