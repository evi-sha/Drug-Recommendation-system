# Drug Recommendation System

An end-to-end ML pipeline that recommends drugs for a given medical condition using patient reviews and side-effect data, built with TF-IDF text features, Random Forest, and Logistic Regression.

## Overview

The model predicts whether a drug is likely to be **effective** (rating ≥ 4/10) for a given condition, using:
- Structured features: side-effect count, severity flags, review length/word count, encoded drug/condition
- Text features: TF-IDF vectors of side-effect descriptions and patient reviews (up to 1,300 combined features)

Trained and evaluated on the [Drugs, Side Effects and Medical Condition](https://www.kaggle.com/datasets/jithinanievarghese/drugs-side-effects-and-medical-condition) dataset (~2,900 drug-condition-review rows after cleaning).

## Key results

| Model | Accuracy | F1-score | ROC-AUC | CV F1 (mean) |
|---|---|---|---|---|
| Random Forest | 0.957 | 0.978 | 0.842 | 0.973 |
| Logistic Regression | 0.767 | 0.861 | 0.853 | 0.874 |

**ROC-AUC is the fairer comparison metric here (~0.84 for both models)** — the accuracy gap comes from `class_weight='balanced'` shifting Logistic Regression's decision threshold toward flagging more minority-class cases, trading precision for recall. Random Forest instead defaults to the majority class more often, giving higher accuracy but lower minority-class recall (0.30 vs 0.80 for LR).

### Why accuracy alone is misleading

~95% of drugs in the dataset have positive ratings, so a model that always predicts "effective" would already score ~95% accuracy. Reporting only accuracy would overstate model quality, so F1 and ROC-AUC are used as the primary evaluation metrics throughout.

### A data leakage bug I caught and fixed

An earlier version of this pipeline accidentally included `rating_num` (the numeric rating) as a **model input feature**, while also using it to build the prediction **target**. This let the model trivially learn the labeling threshold instead of real patterns in side effects and reviews, and inflated accuracy to ~98-99% for both models regardless of algorithm. Removing the leaked feature dropped accuracy to realistic levels and produced the divergent, algorithm-specific results shown above — a useful reminder to always audit feature/target overlap before trusting a high score.

## Tech stack

Python · pandas · scikit-learn (RandomForestClassifier, LogisticRegression, GridSearchCV) · TF-IDF (TfidfVectorizer) · matplotlib

## How to run

1. Open `viva2_fixed.ipynb` in Google Colab (or Jupyter).
2. Run all cells top to bottom.
3. When prompted, upload `drugs_side_effects_drugs_com.csv` ([download here](https://www.kaggle.com/datasets/jithinanievarghese/drugs-side-effects-and-medical-condition)).
4. Enter a medical condition (e.g. "Anxiety") when prompted, to see top-5 drug recommendations.

## Limitations

- Severe class imbalance (~95/5 split) limits how much signal is available for the minority class.
- Many drug-condition pairs have only a single review, so aggregated recommendation scores for those pairs are based on n=1 and should be read as indicative, not statistically robust.
- The effectiveness threshold (rating ≥ 4/10) is a simplification of a more nuanced outcome.

## Author

Evisha Jaison — [GitHub](https://github.com/Evisha) · [LinkedIn](https://linkedin.com/in/evisha-jaison-0298)
