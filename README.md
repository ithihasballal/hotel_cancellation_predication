# Hotel Booking Cancellation Prediction

An end-to-end machine learning classification project that predicts whether a hotel booking will be
cancelled. It compares **14 classification algorithms**, from logistic regression to XGBoost, with a
strong focus on **realistic evaluation**: leakage removal, a time-based split, threshold tuning and
business-cost decisions.

**Best model: XGBoost** with a test ROC-AUC of **0.830**. It catches **86% of cancellations**
at the F1-optimised threshold.

![ROC curves of the best model in each group](outputs/model_plots/roc_best_per_group.png)

---

## Why this project is different

Many notebooks on this dataset report 95%+ accuracy. Those scores come from **data leakage**
(columns that are only filled in after the guest cancels or arrives) and **random splits** (training
on future bookings). This project removes both, so the scores reflect how the model would perform
on real future bookings.

| Common shortcut | This project |
|---|---|
| Keep `reservation_status` (it *is* the answer) | Removed, with 4 other leakage columns |
| Random train/test split | **Time-based split**: train on older bookings, test on newer ones |
| Accuracy as the main metric | ROC-AUC, precision, recall, F1 and confusion matrix |
| Default 0.5 threshold | Threshold chosen on validation data, plus **business-cost thresholds** |

---

## Dataset

[Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle),
from Antonio, Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief.

- 119,390 bookings from a city hotel and a resort hotel in Portugal, July 2015 – August 2017
- 32 columns: lead time, arrival date, stay length, guests, meal, country, market segment, channel,
  deposit type, agent, previous cancellations, price (adr), special requests and more
- Target: `is_canceled` (1 = cancelled, 0 = guest arrived)

---

## Project structure

```
hotel-cancellation-prediction/
├── data/hotel_bookings.csv
├── src/
│   ├── utils.py               pipeline, time-based CV, tuning, threshold, evaluation, comparison table
│   ├── explain.py             weights and odds ratios, feature importance, permutation importance, SHAP
│   ├── linear_models.py       Simple Logistic Regression, Logistic Regression, tuned (L1/L2)
│   ├── simple_models.py       KNN, Naive Bayes, SVM
│   ├── tree_models.py         Decision Tree, Random Forest, Extra Trees
│   ├── ensemble_models.py     Bagging, AdaBoost
│   ├── boosting_models.py     Gradient Boosting, XGBoost, LightGBM
│   └── final_comparison.py    best model, business-cost thresholds, pros and cons
├── outputs/                   plots and results tables
├── eda.py                     exploratory data analysis
├── feature_engineering.py     cleaning, leakage removal, features, time-based split
├── model_training.py          trains and compares the models
├── predict.py                 predicts cancellation risk for new bookings
├── NOTES.md                   how every algorithm and metric works
└── requirements.txt
```

---

## How to run

```bash
python -m venv venv
venv\Scripts\activate              # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt

python eda.py
python feature_engineering.py

python model_training.py linear    # ~1.5 min
python model_training.py simple    # ~7 min
python model_training.py tree      # ~10 min
python model_training.py ensemble  # ~6 min
python model_training.py boosting  # ~7 min
python model_training.py final     # picks the best model (~30 sec)

python predict.py
```

---

## Key findings from EDA

- **37% of bookings were cancelled** (City Hotel 42%, Resort Hotel 28%), so a model that always predicts
  "not cancelled" would already score 63% accuracy. Accuracy alone is misleading.
- **Lead time is the strongest numeric signal:** 9.6% of bookings made 0–7 days ahead were cancelled,
  against 67.7% of those made over a year ahead.
- **Special requests signal commitment:** 48% cancel rate with none, 22% with at least one.
- **Channel matters:** Groups (61%) and online travel agents cancel far more than Direct (15%) or Corporate.
- **"Non Refund" deposits have a 99% cancel rate**, the opposite of what you would expect. 93% of these rows
  are identical copies (group bookings).

![Cancel rate by category](outputs/eda_plots/02_categorical_vs_cancel.png)

---

## Data leakage: the most important step

For every column the question is: *do we know this value at the moment the booking is made?*

| Column | Evidence | Decision |
|---|---|---|
| `reservation_status` | "Canceled"/"No-Show" exactly match `is_canceled = 1` | Removed |
| `reservation_status_date` | date of the cancellation or check-out | Removed |
| `assigned_room_type` | rooms changed at check-in → only 5% of those cancelled | Removed |
| `required_car_parking_spaces` | **0 cancellations in 7,416 bookings**: recorded at arrival | Removed |
| `booking_changes` | can change after booking; adds only +0.004 AUC | Removed |
| `country` | +0.025 AUC, but usually entered when booking | Kept |

A quick leakage test (a decision tree trained on older and tested on newer bookings, with and without each
column) showed that **a score alone can't prove leakage**: country helped more than parking. The decision
is based on *when* the value is known.

---

## Feature engineering

| Step | What was done |
|---|---|
| Wrong rows | removed bookings with 0 guests, negative or extreme price, undefined segment |
| Duplicates | removed 31,980 exact copies (no booking ID; group bookings would dominate the model and the score) |
| New features | `kids`, `total_nights`, `adr_per_person`, `booked_via_agent`, `booked_via_company`, `arrival_month`, `arrival_weekday` |
| Missing values | `agent` → "none", `company` → yes/no flag, `children` → 0, `meal` "Undefined" → "SC" |
| Encoding | one-hot; countries/agents with fewer than 100 training bookings grouped as "infrequent" |
| Split | **time-based**: train Jul 2015 – Mar 2017 (65,373), test Apr – Aug 2017 (21,850) |
| Cross validation | `TimeSeriesSplit`: always train on older data, validate on newer |

The cancel rate rises from 25.2% (train) to 34.5% (test). This **data drift** is part of the real-world challenge.

---

## Results

| Model | CV ROC-AUC | Test ROC-AUC | Precision | Recall | Test F1 | Threshold |
|---|---|---|---|---|---|---|
| Simple Logistic Regression | 0.633 | 0.618 | 0.381 | 0.962 | 0.546 | 0.20 |
| Logistic Regression | 0.788 | 0.809 | 0.518 | 0.873 | 0.650 | 0.17 |
| Logistic Regression (tuned) | 0.790 | 0.810 | 0.505 | 0.894 | 0.646 | 0.16 |
| KNN | 0.794 | 0.774 | 0.495 | 0.838 | 0.622 | 0.22 |
| Naive Bayes | 0.719 | 0.731 | 0.429 | 0.879 | 0.576 | 0.60 |
| SVM* | 0.826 | 0.770 | 0.625 | 0.530 | 0.574 | 0.44 |
| Decision Tree | 0.803 | 0.806 | 0.514 | 0.844 | 0.639 | 0.17 |
| Random Forest | 0.812 | 0.823 | 0.556 | 0.801 | 0.657 | 0.26 |
| Extra Trees | 0.780 | 0.820 | 0.536 | 0.847 | 0.656 | 0.25 |
| Bagging | 0.809 | 0.825 | 0.586 | 0.777 | **0.668** | 0.27 |
| AdaBoost | 0.800 | 0.801 | 0.517 | 0.874 | 0.650 | 0.44 |
| Gradient Boosting | 0.807 | 0.825 | 0.564 | 0.802 | 0.662 | 0.20 |
| **XGBoost** | **0.815** | **0.830** | 0.543 | 0.862 | 0.666 | 0.18 |
| LightGBM | 0.812 | 0.829 | 0.556 | 0.829 | 0.666 | 0.19 |

\*SVM was trained and cross-validated on the newest 10,000 bookings only (training time grows with rows²),
so its CV score is not comparable and it is not ranked.

**How the best model was chosen:** ranked by time-based CV ROC-AUC; models within 0.5% of the best are
treated as a tie and decided by test ROC-AUC. XGBoost had the best score on both.

---

## Logistic regression: weights and bias

### Simple Logistic Regression (one feature)

$$z = w \cdot \text{lead\_time} + b \qquad P(\text{cancel}) = \frac{1}{1 + e^{-z}}$$

| Parameter | Value |
|---|---|
| **w** (weight) | **0.00448** per day |
| **b** (bias / intercept) | **−1.4257** |

$$z = 0.00448 \cdot \text{lead\_time} - 1.4257$$

| Lead time | 0 days | 30 | 100 | 200 | 365 |
|---|---|---|---|---|---|
| z | −1.426 | −1.291 | −0.978 | −0.530 | +0.210 |
| P(cancel) | 19.4% | 21.6% | 27.3% | 37.1% | 55.2% |

**Odds ratio:** each extra day multiplies the odds of cancelling by e^0.00448 = **1.0045**; 100 more days → **×1.57**.
The weights are learned by minimising **log-loss**, `−(1/n) Σ [y·log(p) + (1−y)·log(1−p)]`, with gradient-based optimisation.

![Sigmoid curve](outputs/model_plots/simple_logistic_regression_sigmoid.png)

### Logistic Regression (all features)

$$z = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b, \qquad b = -2.2558$$

| Feature | Weight | Odds ratio | Meaning |
|---|---|---|---|
| deposit_type = Non Refund | +3.064 | ×21.4 | far more likely to cancel (group bookings) |
| agent 9 / agent 240 | +1.90 | ×6.7 | these agents' bookings cancel often |
| agent 152 | −1.864 | ×0.16 | this agent's bookings rarely cancel |
| country = Japan / Austria / Netherlands | −1.27 … −1.19 | ×0.28 – 0.30 | rarely cancel |
| total_of_special_requests | −0.664 | ×0.51 per std | requests signal commitment |

**Worked example (one test booking):** `z = Σ(w·x) + b = 1.911 − 2.256 = −0.345`,
`P = 1 / (1 + e^0.345) = 0.415`, exactly what `predict_proba()` returns.

With L1 regularisation (tuned model), **52 of 143 weights became exactly 0** with the same ROC-AUC.

---

## Threshold tuning and business costs

At the default threshold of 0.5, logistic regression caught only **41%** of cancellations. The threshold is
chosen on the newest 20% of the training data (never on the test set):

![Precision, recall and F1 vs threshold](outputs/model_plots/logistic_regression_threshold.png)

The right threshold depends on what the hotel **does** with a prediction. With XGBoost:

| Use of the prediction | False alarm cost* | Threshold | Cancellations caught | False alarms | Precision |
|---|---|---|---|---|---|
| Reminder email / ask to confirm | 0.2 | 0.10 | 96% | 7,617 | 0.49 |
| Balanced | 1.0 | 0.36 | 56% | 1,837 | 0.70 |
| Overbooking the room | 2.0 | 0.60 | 38% | 1,097 | 0.72 |

\*relative to the cost of one missed cancellation (an empty room). These costs are assumptions that a real
hotel would replace with its own numbers.

---

## Explaining the models

| Model type | Method |
|---|---|
| Logistic regression | weights, bias, odds ratios (one fixed effect per feature) |
| KNN, Naive Bayes, SVM | permutation importance, nearest neighbours, class means, support vectors |
| Trees and ensembles | built-in (Gini) importance and permutation importance |
| Boosting | **SHAP values**: a different contribution for every booking |

**SHAP example (XGBoost):** a Resort booking from Austria through a travel agent, 104 days ahead:

```
Base value (average booking)    −1.100   (25%)
  country = AUT                 −1.309
  market_segment = Offline TA   −1.117
  agent 251                     −1.013
  no special requests           +0.322
  lead time 104 days            +0.286
Log-odds = −4.119  →  probability 1.6%   (matches predict_proba)
```

What drives cancellations (all models agree): **country, agent, special requests, lead time and market segment**.
Longer lead times, longer stays and agent bookings raise the risk; special requests, company bookings and
repeat guests lower it.

![SHAP values](outputs/model_plots/xgboost_shap_beeswarm.png)

---

## What I learned

- **Leakage and the split matter more than the algorithm.** Removing leakage and splitting by time costs
  "accuracy" on paper but gives scores that hold up on future bookings.
- **Simple models are strong baselines:** logistic regression (0.809) was within 0.021 ROC-AUC of XGBoost
  and beat KNN, Naive Bayes and SVM.
- **The top 5 models are within 0.008 ROC-AUC:** the data is now the limit, not the algorithm. Booking IDs,
  guest history or price changes would help more than more tuning.
- **CV can mislead when it is not comparable:** SVM's CV looked best, but it was measured on a 10,000-row
  sample; on the test period it was one of the weakest.
- **The threshold is a business decision**, not a technical default.

---

## Limitations and next steps

- Only two hotels in Portugal (2015–2017); patterns may differ elsewhere.
- No booking ID, so duplicates had to be removed by guesswork.
- Business costs are assumptions.
- Next steps: probability calibration, monitoring drift over time, and a small API or Streamlit app for
  the reservations team.

---

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib, Seaborn, joblib
